from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Union

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENV_API_KEY = "OPENAI_API_KEY"
ENV_EMBED_MODEL = "OPENAI_EMBED_MODEL"

DEFAULT_EMBED_MODEL = "text-embedding-3-small"

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class IndexStats:
    doc_count: int
    chunk_count: int
    storage_dir: Path
    manifest_path: Path


def split_documents(
    docs: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(list(docs))


def get_openai_settings() -> str:
    api_key = os.getenv(ENV_API_KEY, "").strip()
    model = os.getenv(ENV_EMBED_MODEL, DEFAULT_EMBED_MODEL).strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is required. Set it in the environment."
        )
    if not model:
        raise ValueError(
            "OPENAI_EMBED_MODEL is empty. Define an embedding model, for example text-embedding-3-small."
        )
    return model


def get_embeddings(model: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=model)


def probe_embeddings(model: str, embeddings: OpenAIEmbeddings) -> None:
    try:
        embeddings.embed_query("ping")
    except Exception as exc:  
        message = str(exc).lower()
        if "api_key" in message or "authentication" in message:
            raise RuntimeError("Invalid or missing OPENAI_API_KEY.") from exc
        raise RuntimeError(f"Error generating embeddings: {exc}") from exc


def ensure_storage_dir(storage_dir: Union[str, Path]) -> Path:
    storage_path = Path(storage_dir)
    if storage_path.exists() and not storage_path.is_dir():
        raise ValueError(
            f"Storage path exists but is not a directory: {storage_path}"
        )
    if not storage_path.exists():
        try:
            storage_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OSError(
                f"Could not create storage directory at {storage_path}."
            ) from exc
    return storage_path


def save_manifest(
    storage_dir: Union[str, Path],
    seeds: Iterable[str],
    doc_count: int,
    chunk_count: int,
    chunk_size: int,
    chunk_overlap: int,
    embed_model: str,
    vector_store: str,
) -> Path:
    storage_path = Path(storage_dir)
    storage_path.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "chunking": {
            "splitter": "RecursiveCharacterTextSplitter",
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        "embeddings": {
            "provider": "openai",
            "model": embed_model,
        },
        "vector_store": {
            "type": vector_store,
            "path": str(storage_path.resolve()),
        },
    }

    manifest_path = storage_path / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def index_documents(
    docs: Iterable[Document],
    seeds: Optional[Iterable[str]] = None,
    storage_dir: Union[str, Path] = "storage",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IndexStats:
    docs_list = list(docs)
    if not docs_list:
        raise ValueError("No documents were received for indexing.")

    chunks = split_documents(
        docs_list,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("The chunking process produced no results. Check the content of the documents.")

    storage_path = ensure_storage_dir(storage_dir)

    embed_model = get_openai_settings()
    embeddings = get_embeddings(model=embed_model)
    probe_embeddings(model=embed_model, embeddings=embeddings)

    vector_index = FAISS.from_documents(chunks, embeddings)
    vector_index.save_local(str(storage_path))

    manifest_path = save_manifest(
        storage_dir=storage_path,
        seeds=seeds or [],
        doc_count=len(docs_list),
        chunk_count=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model=embed_model,
        vector_store="faiss",
    )

    return IndexStats(
        doc_count=len(docs_list),
        chunk_count=len(chunks),
        storage_dir=storage_path,
        manifest_path=manifest_path,
    )