"""
One-time ingestion: Microsoft 365 (OneDrive) auth, download, parse, chunk.
Run: python -m rag.ingest   or   python rag/ingest.py
"""
import json
import os
import re
import unicodedata
import uuid
from pathlib import Path
from typing import List, Tuple

import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from msal import PublicClientApplication


from rag.config_loader import load_config

BASE_DIR = Path(os.environ.get("RAG_DATA_DIR", Path(__file__).resolve().parent)).resolve()
METADATA_PATH = BASE_DIR / "metadata.json"
DOWNLOAD_DIR = BASE_DIR / "downloads"
CHUNKS_PATH = BASE_DIR / "output" / "chunks.jsonl"

SCOPES = [
    "https://graph.microsoft.com/User.Read",
    "https://graph.microsoft.com/Files.Read.All",
    "https://graph.microsoft.com/Sites.Read.All",
]


def authenticate(client_id: str, tenant_id: str) -> dict:
    authority = f"https://login.microsoftonline.com/{tenant_id}"
    app = PublicClientApplication(client_id, authority=authority)

    result = None
    accounts = app.get_accounts()
    if accounts:
        result = app.acquire_token_silent(SCOPES, account=accounts[0])

    if not result:
        flow = app.initiate_device_flow(scopes=SCOPES)
        if "user_code" not in flow:
            raise ValueError("Failed to create device flow. Check app registration settings.")
        print(flow["message"])
        print("\nOpen the link above and enter the code to authenticate.\n")
        result = app.acquire_token_by_device_flow(flow)

    if "access_token" not in result:
        raise RuntimeError(f"Authentication failed: {json.dumps(result, indent=2)}")

    print("Authentication successful.")
    return {"Authorization": f"Bearer {result['access_token']}"}


def fetch_root_metadata(headers: dict) -> List[dict]:
    url = "https://graph.microsoft.com/v1.0/me/drive/root/children"
    response = requests.get(url, headers=headers, timeout=60)
    response.raise_for_status()
    data = response.json()
    items = data.get("value", [])

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    print(f"Saved metadata for {len(items)} root items to {METADATA_PATH}")
    return items


def graph_get_children(headers: dict, item_id: str | None = None) -> List[dict]:
    if item_id is None:
        url = "https://graph.microsoft.com/v1.0/me/drive/root/children"
    else:
        url = f"https://graph.microsoft.com/v1.0/me/drive/items/{item_id}/children"

    all_items: List[dict] = []
    while url:
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        data = response.json()
        all_items.extend(data.get("value", []))
        url = data.get("@odata.nextLink")
    return all_items


def safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "_", name)
    return cleaned.strip() or "unnamed_file"


def _download_graph_file(headers: dict, item_id: str, target_path: Path) -> None:
    content_url = f"https://graph.microsoft.com/v1.0/me/drive/items/{item_id}/content"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(content_url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(target_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)


def download_files(items: List[dict], headers: dict) -> Tuple[List[Path], dict]:
    """Download files (recursive folders); return (paths, relpath_to_weburl) for citation links."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_paths: List[Path] = []
    name_to_weburl: dict = {}
    visited_folders: set[str] = set()

    def walk(current_items: List[dict], rel_dir: Path) -> None:
        for item in current_items:
            item_id = item.get("id")
            if not item_id:
                continue

            name = safe_filename(item.get("name", "unnamed"))

            if "folder" in item:
                folder_key = str(item_id)
                if folder_key in visited_folders:
                    continue
                visited_folders.add(folder_key)
                next_rel_dir = rel_dir / name
                try:
                    child_items = graph_get_children(headers, item_id=item_id)
                    print(f"Entering folder: {next_rel_dir} ({len(child_items)} items)")
                    walk(child_items, next_rel_dir)
                except requests.RequestException as exc:
                    print(f"Failed listing folder {name}: {exc}")
                continue

            if "file" not in item:
                continue

            web_url = item.get("webUrl") or ""
            if web_url:
                rel_key = str((rel_dir / name).as_posix())
                name_to_weburl[rel_key] = web_url

            target_path = DOWNLOAD_DIR / rel_dir / name
            try:
                _download_graph_file(headers, item_id, target_path)
                downloaded_paths.append(target_path)
                print(f"Downloaded: {target_path.relative_to(DOWNLOAD_DIR)}")
            except requests.RequestException as exc:
                print(f"Failed to download {target_path.name}: {exc}")

    walk(items, Path())

    print(f"Downloaded {len(downloaded_paths)} files to {DOWNLOAD_DIR}")
    return downloaded_paths, name_to_weburl


def _read_pdf(path: Path) -> Tuple[str, List[int]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    text_parts = []
    pages = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        if page_text.strip():
            text_parts.append(page_text)
            pages.append(i + 1)
    return "\n".join(text_parts), pages


def _read_docx(path: Path) -> Tuple[str, List[int]]:
    from docx import Document

    doc = Document(str(path))
    text_parts: List[str] = []
    for p in doc.paragraphs:
        if not p.text or not p.text.strip():
            continue
        style_name = ""
        if p.style is not None and p.style.name:
            style_name = p.style.name.lower()
        if "heading" in style_name:
            text_parts.append(f"[Heading] {p.text.strip()}")
        else:
            text_parts.append(p.text.strip())
    return "\n".join(text_parts), []


def _read_pptx(path: Path) -> Tuple[str, List[int]]:
    from pptx import Presentation

    prs = Presentation(str(path))

    def _shape_text(shape) -> List[str]:
        parts: List[str] = []
        if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                text = paragraph.text
                if text and text.strip():
                    parts.append(text.strip())
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    text = cell.text
                    if text and text.strip():
                        parts.append(text.strip())
        return parts

    text_parts: List[str] = []
    pages: List[int] = []
    for idx, slide in enumerate(prs.slides):
        slide_text: List[str] = []
        for shape in slide.shapes:
            slide_text.extend(_shape_text(shape))
        if getattr(slide, "has_notes_slide", False) and slide.has_notes_slide:
            for shape in slide.notes_slide.shapes:
                slide_text.extend(_shape_text(shape))
        if slide_text:
            text_parts.append(f"[Slide {idx + 1}]\n" + "\n".join(slide_text))
            pages.append(idx + 1)
    return "\n\n".join(text_parts), pages


def _read_text(path: Path) -> Tuple[str, List[int]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as r:
        return r.read(), []


def _read_xlsx(path: Path) -> Tuple[str, List[int]]:
    from openpyxl import load_workbook

    wb = load_workbook(filename=str(path), data_only=True, read_only=True)
    sheet_texts: List[str] = []

    for sheet in wb.worksheets:
        rows_text: List[str] = []
        for row in sheet.iter_rows(values_only=True):
            cells = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
            if cells:
                rows_text.append(" | ".join(cells))
        if rows_text:
            sheet_texts.append(f"[Sheet: {sheet.title}]\n" + "\n".join(rows_text))

    wb.close()
    return "\n\n".join(sheet_texts), []


def parse_file(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw_text, pages = _read_pdf(path)
    elif suffix in {".docx", ".doc"}:
        raw_text, pages = _read_docx(path)
    elif suffix in {".pptx", ".ppt"}:
        raw_text, pages = _read_pptx(path)
    elif suffix in {".xlsx", ".xlsm"}:
        raw_text, pages = _read_xlsx(path)
    elif suffix in {".txt", ".md", ".csv", ".json", ".log"}:
        raw_text, pages = _read_text(path)
    else:
        raw_text, pages = "", []

    return {
        "doc_id": str(uuid.uuid4()),
        "source_path": str(path),
        "file_type": path.suffix.lstrip("."),
        "raw_text": raw_text or "",
        "pages": sorted(set(p for p in pages if p)),
    }


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"Page \d+", "", text, flags=re.IGNORECASE)
    return text.strip()


def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_text(doc: dict) -> List[dict]:
    splitter = get_splitter()
    chunks = splitter.split_text(doc["clean_text"])
    out = []
    for i, chunk in enumerate(chunks):
        meta = {
            "source_path": doc["source_path"],
            "file_type": doc["file_type"],
            "pages": doc["pages"],
        }
        if doc.get("source_url"):
            meta["source_url"] = doc["source_url"]
        out.append(
            {
                "doc_id": doc["doc_id"],
                "chunk_id": f"{doc['doc_id']}_{i:04d}",
                "chunk_index": i,
                "text": chunk,
                "metadata": meta,
            }
        )
    return out


def chunk_downloaded_files(paths: List[Path], name_to_weburl: dict) -> int:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_chunks: List[dict] = []

    for path in paths:
        print(f"Parsing: {path}")
        try:
            doc = parse_file(path)
            try:
                rel_key = path.relative_to(DOWNLOAD_DIR).as_posix()
            except ValueError:
                rel_key = path.name
            doc["source_url"] = name_to_weburl.get(rel_key, "") or name_to_weburl.get(path.name, "")
            doc["clean_text"] = clean_text(doc["raw_text"])
            if not doc["clean_text"]:
                print(f"Skipping {path.name} (no extractable text)")
                continue
            all_chunks.extend(chunk_text(doc))
        except Exception as exc:
            print(f"Failed parsing {path.name}: {exc}")

    with open(CHUNKS_PATH, "w", encoding="utf-8") as w:
        for chunk in all_chunks:
            w.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_chunks)} chunks to {CHUNKS_PATH}")
    return len(all_chunks)


def main() -> None:
    config = load_config()
    if not config.get("CLIENT_ID") or not config.get("TENANT_ID"):
        raise ValueError(
            "rag/config.json must contain CLIENT_ID and TENANT_ID. "
            "Copy rag/config.example.json to rag/config.json and fill in your Azure app values."
        )
    print(f"Using data directory: {BASE_DIR}")
    print(f"Metadata output: {METADATA_PATH}")
    print(f"Download directory: {DOWNLOAD_DIR}")
    print(f"Chunks output: {CHUNKS_PATH}")
    headers = authenticate(config["CLIENT_ID"], config["TENANT_ID"])
    items = fetch_root_metadata(headers)
    downloaded, name_to_weburl = download_files(items, headers)
    chunk_downloaded_files(downloaded, name_to_weburl)


if __name__ == "__main__":
    main()
