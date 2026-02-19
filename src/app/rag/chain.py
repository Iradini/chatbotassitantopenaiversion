from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

ENV_OPENAI_API_KEY = "OPENAI_API_KEY"
ENV_LLM_MODEL = "OPENAI_MODEL"
ENV_EMBED_MODEL = "OPENAI_EMBED_MODEL"
ENV_VECTORSTORE_DIR = "VECTORSTORE_DIR"
ENV_VECTORSTORE_IMPL = "VECTORSTORE_IMPL"

DEFAULT_LLM_MODEL = "gpt-4o"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"
DEFAULT_VECTORSTORE_DIR = "./storage"
DEFAULT_VECTORSTORE_IMPL = "faiss"

TOP_K = 8

PROMPT_TEMPLATE = """You are an assistant that answers ONLY using the provided context.
Respond in the same language as the question.
If the context does NOT support the answer, respond EXACTLY:
I did not found that information from the sources.

Context:
{context}

Question:
{question}

Instructions:
- Extract the answer directly from the context.
- If the answer is not explicitly stated, return the exact fallback message.

Answer:"""


def _get_env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()

def _required_openai_key() -> str:
    key = os.getenv(ENV_OPENAI_API_KEY, "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is required. Set it in the environment.")
    return key

def _get_embeddings() -> OpenAIEmbeddings:
    _required_openai_key()
    embed_model = _get_env(ENV_EMBED_MODEL, DEFAULT_EMBED_MODEL)
    if not embed_model:
        raise ValueError("OPENI_EMBED_MODEL is empty.")
    return OpenAIEmbeddings(model=embed_model)

def _load_vectorstore() -> object:
    impl = _get_env(ENV_VECTORSTORE_IMPL, DEFAULT_VECTORSTORE_IMPL).lower()
    dir_path = Path(_get_env(ENV_VECTORSTORE_DIR, DEFAULT_VECTORSTORE_DIR))
    if not dir_path.exists():
        raise FileNotFoundError(
            f"Vectorstore directory does not exist: {dir_path}"
        )
    
    embeddings = _get_embeddings()

    if impl == "faiss":
        return FAISS.load_local(
            str(dir_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    if impl == "chroma":
        return Chroma(
            persist_directory=str(dir_path),
            embedding_function=embeddings,
        )
    raise ValueError("VECTORSTORE_IMPL must be 'faiss' or 'chroma'.")


def _unique_sources(docs: Iterable) -> List[str]:
    seen = set()
    sources: List[str] = []
    for doc in docs:
        source = doc.metadata.get("source")
        if source and source not in seen:
            seen.add(source)
            sources.append(source)
    return sources

def _extract_answer_text(answer) -> str:
    if hasattr(answer, "content"):
        return answer.content
    if hasattr(answer, "message") and hasattr(answer.message, "content"):
        return answer.message.content
    if isinstance(answer, dict):
        if "content" in answer:
            return answer["content"]
        if "message" in answer and isinstance(answer["message"], dict):
            return answer["message"].get("content", "")
    return str(answer)

def build_chain():
    vectorstore = _load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": 20}
    )

    _required_openai_key()
    llm = ChatOpenAI(
        model =_get_env(ENV_LLM_MODEL, DEFAULT_LLM_MODEL),
        temperature=0,
    )

    def _invoke(input_data):
        question = input_data["question"] if isinstance(input_data, dict) else str(input_data)
        all_docs = retriever.invoke(question)
        
        web_docs = []
        pdf_docs = []

        for d in all_docs:
            src = d.metadata.get("source", "")
            if src.startswith("presentation:"):
                pdf_docs.append(d)
            else:
                web_docs.append(d)
          
        question_lower = question.lower()

        if any(keyword in question_lower for keyword in ["service", "services", "offer", "ofrece", "servicios"]):
            priorized_docs = web_docs + pdf_docs
        elif any(keyword in question_lower for keyword in ["founded", "established", "year founded", "year", "funded", "fundada"]):
            priorized_docs = pdf_docs + web_docs
        else:
            priorized_docs = all_docs

        docs = priorized_docs[:TOP_K]
        if not docs:
            return "I did not find that information in the indexed sources."

        context = "\n\n".join(
            doc.page_content for doc in docs if getattr(doc, "page_content", None)
        ).strip()

        if not context:
            return "I did not find that information in the indexed sources."
        
        sources = _unique_sources(docs)
        if not sources:
            return "I did not find that information in the indexed sources."
        
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        answer = llm.invoke(prompt)
        answer_text = _extract_answer_text(answer).strip()
        
        sources_block = "\n".join(f"- {url}" for url in sources)
        return f"{answer_text}\n\nSources:\n{sources_block}"
    
    return RunnableLambda(_invoke)