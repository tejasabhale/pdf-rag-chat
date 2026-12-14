"""
Streamlit RAG app (PDF -> chunks -> Gemini embeddings -> Chroma -> Groq LLM)

Anyone can upload PDFs, delete them, and chat.

Run:  streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
PERSIST_DIR = "chroma_db"
# IMPORTANT: the SAME embedding model must be used for indexing and querying.
EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context,
say: "I could not find the answer in the document." """,
        ),
        ("human", "Context: {context}\n\nQuestion: {question}"),
    ]
)

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")


# ----------------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------------
@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


@st.cache_resource
def get_vectorstore():
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=get_embeddings(),
    )


@st.cache_resource
def get_llm():
    return ChatGroq(model=LLM_MODEL)


# ----------------------------------------------------------------------------
# Knowledge-base helpers
# ----------------------------------------------------------------------------
def indexed_files() -> dict:
    """Return {filename: chunk_count} for everything stored in Chroma."""
    data = get_vectorstore().get(include=["metadatas"])
    counts: dict = {}
    for meta in data.get("metadatas", []):
        name = (meta or {}).get("source_name", "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def delete_file(name: str):
    vs = get_vectorstore()
    ids = vs.get(where={"source_name": name}).get("ids", [])
    if ids:
        vs.delete(ids=ids)


def ingest_pdf(uploaded_file) -> int:
    """Load -> split -> embed -> store. Returns number of chunks added."""
    # Replace the file if it was already indexed
    if uploaded_file.name in indexed_files():
        delete_file(uploaded_file.name)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        docs = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    for d in docs:
        d.metadata["source_name"] = uploaded_file.name  # readable name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0

    get_vectorstore().add_documents(chunks)
    return len(chunks)


def answer(query: str, k: int, fetch_k: int, lambda_mult: float):
    retriever = get_vectorstore().as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
    )
    docs = retriever.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)
    final_prompt = PROMPT.invoke({"context": context, "question": query})
    response = get_llm().invoke(final_prompt)
    return response.content, docs


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        st.markdown("### Retrieval settings")
        k = st.slider("k (chunks to use)", 1, 10, 4)
        fetch_k = st.slider("fetch_k (candidates)", k, 30, max(10, k))
        lambda_mult = st.slider("lambda_mult (diversity ↔ relevance)", 0.0, 1.0, 0.5, 0.1)

        st.divider()
        st.markdown("### Upload PDFs")
        uploads = st.file_uploader(
            "Choose PDF files", type="pdf", accept_multiple_files=True
        )
        if st.button("Index uploaded PDFs", disabled=not uploads, use_container_width=True):
            with st.spinner("Processing..."):
                for f in uploads:
                    try:
                        n = ingest_pdf(f)
                        if n:
                            st.success(f"{f.name}: {n} chunks added")
                        else:
                            st.warning(f"{f.name}: no text found (scanned PDF?)")
                    except Exception as e:
                        st.error(f"{f.name}: {e}")

        st.divider()
        st.markdown("### Knowledge base")
        files = indexed_files()
        if not files:
            st.info("No documents indexed yet.")
        for name, n in files.items():
            c1, c2 = st.columns([4, 1])
            c1.caption(f"📘 {name} ({n} chunks)")
            if c2.button("🗑", key=f"del_{name}", help="Delete"):
                delete_file(name)
                st.rerun()

        if files and st.button("⚠️ Clear entire knowledge base", use_container_width=True):
            for name in list(files):
                delete_file(name)
            st.rerun()

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return k, fetch_k, lambda_mult


# ----------------------------------------------------------------------------
# Main chat
# ----------------------------------------------------------------------------
def render_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.caption(f"**{s['file']}** · page {s['page']}")
            st.write(s["text"])


def main():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    k, fetch_k, lambda_mult = sidebar()

    st.title("📄 Chat with your documents")

    if not indexed_files():
        st.info("Upload and index a PDF from the sidebar to get started.")
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    query = st.chat_input("Ask something about the documents...")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply, docs = answer(query, k, fetch_k, lambda_mult)
            except Exception as e:
                reply, docs = f"⚠️ Error: {e}", []
        st.markdown(reply)

        sources = [
            {
                "file": d.metadata.get("source_name", "unknown"),
                "page": d.metadata.get("page", 0) + 1,  # PyPDFLoader is 0-indexed
                "text": d.page_content[:500] + ("..." if len(d.page_content) > 500 else ""),
            }
            for d in docs
        ]
        if sources:
            render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )


main()