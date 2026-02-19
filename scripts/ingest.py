from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.app.ingest.loader import DEFAULT_SEEDS, load_urls, load_presentation
from src.app.ingest.indexer import index_documents


def main() -> None:
    load_dotenv(ROOT / ".env")

    storage_dir = os.getenv("VECTORSTORE_DIR")
    if storage_dir:
        storage_dir = Path(storage_dir)
    else: 
        storage_dir = ROOT / "storage"

    parser = argparse.ArgumentParser()
    parser.add_argument("--presentation", type=str,default=None, help="Path to presentation PDF")
    args = parser.parse_args()

    try:
        web_docs = load_urls(DEFAULT_SEEDS)
        pdf_docs = []
        if args.presentation:
            pdf_docs = load_presentation(args.presentation)
        
        docs = web_docs + pdf_docs
        stats = index_documents(
            docs=docs,
            seeds=DEFAULT_SEEDS,
            storage_dir=storage_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from exc

    print("Ingestion complete.")
    print(f"Web docs: {len(web_docs)}")
    print(f"PDF pages: {len(pdf_docs)}")
    print(f"Total docs: {stats.doc_count}")
    print(f"Chunks: {stats.chunk_count}")
    print(f"Vector store: {stats.storage_dir}")
    print(f"Manifest: {stats.manifest_path}")


if __name__ == "__main__":
    main()
