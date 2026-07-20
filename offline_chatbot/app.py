"""
ARCHITECTURE OVERVIEW:
This application is an entirely offline, privacy-first Document Chatbot.
It uses Retrieval-Augmented Generation (RAG) to answer questions based on uploaded documents.

Core Components:
- LLM Provider: Ollama (runs locally, default model: llama3.2:3b)
- Embedding Model: SentenceTransformers (runs locally)
- Vector DB: FAISS (Facebook AI Similarity Search)
- Parsing: PyMuPDF (PDF), python-docx (Word), easyocr (Images)
- Framework: Streamlit
"""
import os
import pickle
import json
import re
import io
import hashlib
import typing
import datetime
import socket

def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import streamlit as st
import numpy as np
import requests
import fitz
import pdfplumber
from docx import Document as DocxDocument
from PIL import Image
import easyocr

from sentence_transformers import SentenceTransformer
import faiss

# CONFIGURATION

OLLAMA_BASE_URL  = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL     = "llama3.2:3b"
EMBED_MODEL_NAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_models", "paraphrase-multilingual-MiniLM-L12-v2")

CHUNK_SIZE        = 800
CHUNK_OVERLAP     = 150
TOP_K             = 6
SIM_THRESHOLD     = 0.20
MIN_EXTRACT_CHARS = 80

# Admin password for Organization mode
ADMIN_PASSWORD = "admin123"

# Base persistent storage path
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")

# PAGE CONFIG

st.set_page_config(page_title="AI Document Chatbot", page_icon="🤖", layout="wide")

# SESSION STATE & MODE SWITCHING

if "app_mode"       not in st.session_state: st.session_state.app_mode = None
if "messages"       not in st.session_state: st.session_state.messages = []
if "vector_store"   not in st.session_state: st.session_state.vector_store = None
if "chunks"         not in st.session_state: st.session_state.chunks = []
if "index_loaded"   not in st.session_state: st.session_state.index_loaded = False
if "is_admin"       not in st.session_state: st.session_state.is_admin = False
if "admin_msg"      not in st.session_state: st.session_state.admin_msg = ""
# Used for Personal Mode (in-memory)
if "processed_file_hashes" not in st.session_state: st.session_state.processed_file_hashes = {}
if "index_stats"           not in st.session_state: st.session_state.index_stats = {}
if "admin_uploaded_hashes" not in st.session_state: st.session_state.admin_uploaded_hashes = set()

def get_data_dir() -> str:
    folder = "personal" if st.session_state.app_mode == "Personal" else "org"
    return os.path.join(DATA_DIR, folder)

def get_docs_dir() -> str:
    return os.path.join(get_data_dir(), "documents")

def get_index_dir() -> str:
    return os.path.join(get_data_dir(), "faiss_index")

def get_meta_file() -> str:
    return os.path.join(get_data_dir(), "metadata.json")

def ensure_folders_exist():
    os.makedirs(get_docs_dir(), exist_ok=True)
    os.makedirs(get_index_dir(), exist_ok=True)

def switch_mode(new_mode: str | None):
    st.session_state.app_mode = new_mode
    st.session_state.messages = []
    st.session_state.vector_store = None
    st.session_state.chunks = []
    st.session_state.index_loaded = False
    st.session_state.is_admin = False
    st.session_state.admin_msg = ""
    st.session_state.processed_file_hashes = {}
    st.session_state.index_stats = {}
    if new_mode is not None:
        if new_mode == "Organization":
            ensure_folders_exist()
            if load_index_from_disk():
                st.session_state.index_loaded = True
    
            
# OLLAMA API

def call_ollama_stream(messages: list[dict], max_tokens: int = 1024, temperature: float = 0.2):
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model":    OLLAMA_MODEL,
        "messages": messages,
        "stream":   True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    try:
        resp = requests.post(url, json=payload, stream=True, timeout=300)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                if "message" in data and "content" in data["message"]:
                    yield data["message"]["content"]
    except requests.exceptions.ConnectionError:
        yield "Cannot connect to Ollama. Make sure it is running: `ollama serve`"
    except requests.exceptions.Timeout:
        yield "Ollama request timed out. The model may still be loading, please try again."
    except Exception as exc:
        yield f"Ollama error: {exc}"


def call_ollama(messages: list[dict], max_tokens: int = 100, temperature: float = 0.0) -> str:
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model":    OLLAMA_MODEL,
        "messages": messages,
        "stream":   False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")
    except Exception:
        return ""

def rewrite_query(query: str, chat_history: list[dict] | None = None) -> str:
    """Uses the local LLM to rewrite short queries into descriptive search terms based on chat history."""
    if not chat_history:
        return query
        
    history_text = ""
    for msg in chat_history[-4:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"
        
    system_msg = {
        "role": "system",
        "content": (
            "You are a search query expander. "
            "Rewrite the user's latest short query into a highly descriptive, standalone search query using context from the recent conversation. "
            "Resolve any pronouns (e.g., 'it') or vague follow-ups (e.g., 'in detail'). "
            "Respond ONLY with the expanded query. Do not add quotes, explanations, or introductory text."
        )
    }
    user_msg = {
        "role": "user",
        "content": f"Recent conversation:\n{history_text}\nLatest User Query: {query}\n\nExpanded Query:"
    }
    
    expanded = call_ollama([system_msg, user_msg], max_tokens=50, temperature=0.0)
    
    if not expanded or len(expanded) < 3 or "error" in expanded.lower():
        return query
    return expanded.strip().strip("'\"")


def check_ollama_connection() -> bool:
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


# PERSISTENT STORAGE - SAVE / LOAD (Org Mode Only)

def save_metadata(metadata: dict) -> None:
    with open(get_meta_file(), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def load_metadata() -> dict:
    if os.path.exists(get_meta_file()):
        try:
            with open(get_meta_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_index_to_disk(chunks: list[dict]) -> None:
    if st.session_state.vector_store is None:
        return
    try:
        faiss.write_index(
            st.session_state.vector_store,
            os.path.join(get_index_dir(), "faiss.index")
        )
        with open(os.path.join(get_index_dir(), "chunks.pkl"), "wb") as f:
            pickle.dump(chunks, f)
    except Exception as e:
        st.error(f"Failed to save index: {e}")


def load_index_from_disk() -> bool:
    index_path  = os.path.join(get_index_dir(), "faiss.index")
    chunks_path = os.path.join(get_index_dir(), "chunks.pkl")
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        return False
    try:
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        st.session_state.vector_store = index
        st.session_state.chunks       = chunks
        return True
    except Exception:
        return False


def save_document_to_disk(uploaded_file) -> str:
    dest = os.path.join(get_docs_dir(), uploaded_file.name)
    uploaded_file.seek(0)
    with open(dest, "wb") as f:
        f.write(uploaded_file.read())
    return dest


def delete_document_from_disk(filename: str) -> None:
    path = os.path.join(get_docs_dir(), filename)
    if os.path.exists(path):
        os.remove(path)


def list_saved_documents() -> list[str]:
    supported = {".pdf", ".txt", ".docx", ".jpg", ".jpeg", ".png"}
    if not os.path.exists(get_docs_dir()):
        return []
    files = [
        f for f in os.listdir(get_docs_dir())
        if os.path.splitext(f)[1].lower() in supported
    ]
    return sorted(files)


# TEXT EXTRACTION

def _non_ws_len(text: str) -> int:
    return len(text.replace(" ", "").replace("\n", "").replace("\t", ""))


EASYOCR_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_models", "easyocr_models")

@st.cache_resource(show_spinner="Loading OCR engine...")
def load_ocr_reader():
    return easyocr.Reader(["en", "hi"], gpu=True, model_storage_directory=EASYOCR_MODELS_DIR, download_enabled=False)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    # Layer 1: PyMuPDF plain text
    try:
        parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                parts.append(str(page.get_text("text")))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 2: block-level extraction
    try:
        parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                raw_blocks = page.get_text("blocks")
                blocks = raw_blocks if isinstance(raw_blocks, list) else []
                page_lines = [b[4] for b in blocks if len(b) > 4 and isinstance(b[4], str)]
                parts.append("\n".join(page_lines))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 3: word-level extraction
    try:
        parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                raw_words = page.get_text("words")
                words = raw_words if isinstance(raw_words, list) else []
                page_words = [w[4] for w in words if len(w) > 4 and isinstance(w[4], str)]
                parts.append(" ".join(page_words))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 4: pdfplumber
    try:
        parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(layout=True) or ""
                if not page_text.strip():
                    words_list = page.extract_words()
                    page_text = " ".join(w["text"] for w in words_list)
                parts.append(page_text)
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 5: EasyOCR fallback for scanned PDFs
    try:
        reader = load_ocr_reader()
        all_text = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            num_pages = len(doc)
            progress_bar = None
            if num_pages > 0:
                progress_bar = st.progress(0, text=f"OCR: Processing page 1 of {num_pages}...")
            for page_num in range(num_pages):
                if progress_bar is not None:
                    progress_bar.progress(
                        page_num / num_pages,
                        text=f"OCR: Processing page {page_num + 1} of {num_pages}..."
                    )
                page = doc[page_num]
                mat = fitz.Matrix(1.5, 1.5)
                pix = page.get_pixmap(matrix=mat)
                img_bytes = pix.tobytes("png")
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                image_np = np.array(image)
                page_results = reader.readtext(image_np, detail=0, paragraph=True)
                all_text.append("\n".join(str(r) for r in page_results))
            if progress_bar is not None:
                progress_bar.empty()
        result = "\n".join(all_text)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = DocxDocument(io.BytesIO(file_bytes))
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = "  |  ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text_from_image(file_bytes: bytes) -> str:
    reader = load_ocr_reader()
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image_np = np.array(image)
    results = reader.readtext(image_np, detail=0, paragraph=True)
    return "\n".join(str(r) for r in results)


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext == "docx":
        return extract_text_from_docx(file_bytes)
    elif ext == "txt":
        return extract_text_from_txt(file_bytes)
    elif ext in ("jpg", "jpeg", "png"):
        return extract_text_from_image(file_bytes)
    return ""


# CHUNKING

def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int    = CHUNK_OVERLAP,
) -> list[dict]:
    # Split large documents into smaller chunks (e.g., 500 words).
    # This ensures we do not exceed the LLM context limit and improves search accuracy.
    chunks: list[dict] = []
    
    text = "\n".join(line.strip() for line in text.split("\n") if line.strip())
    start = 0
    while start < len(text):
        end = start + chunk_size
        old_start = start
        
        if end < len(text):
            break_point = text.rfind("\n", start, end)
            if break_point == -1 or break_point <= start:
                break_point = text.rfind(". ", start, end)
            if break_point == -1 or break_point <= start:
                break_point = text.rfind(" ", start, end)
            if break_point > start:
                end = break_point + 1
                
        chunk_content = text[start:end].strip()
        if len(chunk_content) > 20:
            chunks.append({"text": chunk_content, "source": source_name})
            
        start = end - overlap
        
        # Security to prevent infinite loops if overlap pushes start backwards
        if start <= old_start:
            start = old_start + 1
            
    return chunks


# EMBEDDINGS & FAISS INDEX

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    model = load_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return (embeddings / norms).astype("float32")


def build_index(chunks: list[dict]) -> None:
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    st.session_state.vector_store = index
    st.session_state.chunks = list(chunks)


# IN-MEMORY PROCESSING (Personal Mode)

def _file_hash(uf) -> str:
    return hashlib.md5(f"{uf.name}_{uf.size}".encode()).hexdigest()

def process_uploaded_files(uploaded_files: list) -> None:
    """Extract text, chunk, and index uploaded files in memory."""
    current_hashes = {}
    for uf in uploaded_files:
        try:
            current_hashes[uf.name] = _file_hash(uf)
        except Exception:
            continue

    if current_hashes == st.session_state.processed_file_hashes:
        return

    # Reset everything and rebuild from scratch
    st.session_state.vector_store          = None
    st.session_state.chunks                = []
    st.session_state.index_stats           = {}
    st.session_state.processed_file_hashes = current_hashes

    all_chunks = []

    for uf in uploaded_files:
        ext = uf.name.rsplit(".", 1)[-1].lower()
        is_image = ext in ("jpg", "jpeg", "png")

        if is_image:
            spinner_msg = f"Running OCR on {uf.name}..."
        else:
            spinner_msg = f"Extracting text from {uf.name}... (may run OCR if scanned)"
            
        with st.spinner(spinner_msg):
            file_bytes = uf.getvalue()
            text = extract_text_from_bytes(file_bytes, uf.name)

        if not text.strip():
            if is_image:
                msg = (
                    f"{uf.name} - OCR found no text.\n\n"
                    "Make sure the image is clear and not blurry.\n"
                    "Try a higher resolution photo."
                )
            else:
                msg = (
                    f"{uf.name} - no text could be extracted even after OCR.\n\n"
                    "The PDF may be corrupted, password-protected, or too low resolution.\n"
                    "Try: scan at higher DPI, or screenshot individual pages and upload as PNG."
                )
            st.sidebar.error(msg)
            st.session_state.index_stats[uf.name] = 0
            continue

        with st.spinner(f"Chunking {uf.name}..."):
            chunks = chunk_text(text, uf.name)

        all_chunks.extend(chunks)
        st.session_state.index_stats[uf.name] = len(chunks)

    if all_chunks:
        with st.spinner("Building vector index..."):
            build_index(all_chunks)
        total = sum(st.session_state.index_stats.values())
        st.sidebar.success(f"Indexed {total} chunks across {len(uploaded_files)} file(s).")


# REBUILD INDEX FROM DISK (Organization Mode)

def rebuild_index_from_disk() -> dict:
    saved_files = list_saved_documents()
    if not saved_files:
        st.session_state.vector_store = None
        st.session_state.chunks = []
        return {}

    all_chunks: list[dict] = []
    stats: dict = {}

    for filename in saved_files:
        filepath = os.path.join(get_docs_dir(), filename)
        ext = filename.rsplit(".", 1)[-1].lower()
        is_image = ext in ("jpg", "jpeg", "png")
        spinner_msg = (
            f"Running OCR on {filename}..."
            if is_image
            else f"Extracting text from {filename}... (may OCR if scanned)"
        )
        with st.spinner(spinner_msg):
            with open(filepath, "rb") as f:
                file_bytes = f.read()
            text = extract_text_from_bytes(file_bytes, filename)

        if not text.strip():
            st.sidebar.error(f"⚠️ {filename} - no text could be extracted.")
            stats[filename] = 0
            continue

        with st.spinner(f"Chunking {filename}..."):
            chunks = chunk_text(text, filename)
        all_chunks.extend(chunks)
        stats[filename] = len(chunks)

    if all_chunks:
        with st.spinner("Building vector index..."):
            build_index(all_chunks)
        save_index_to_disk(all_chunks)

    metadata = load_metadata()
    for fname, count in stats.items():
        if fname not in metadata:
            metadata[fname] = {}
        metadata[fname]["chunk_count"] = count
    save_metadata(metadata)

    return stats


# RETRIEVAL & ANSWER GENERATION

def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    if st.session_state.vector_store is None or not st.session_state.chunks:
        return []
    framed = f"Relevant information, details, or sections concerning: {query}"
    q_embed = embed_texts([framed])
    scores, indices = st.session_state.vector_store.search(q_embed, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if float(score) < SIM_THRESHOLD:
            continue
        chunk = st.session_state.chunks[idx].copy()
        chunk["score"] = round(float(score), 4)
        results.append(chunk)
    return results


def build_messages(
    context_chunks: list[dict],
    question: str,
    language: str,
    chat_history: list[dict] | None = None
) -> list[dict]:
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    lang_instruction = {
        "English": "Respond in English.",
        "Hindi": (
            "Respond only in Hindi. "
            "Provide a complete and detailed answer in Hindi. "
            "Use bullet points whenever appropriate. "
            "Do not shorten the answer."
        ),
        "Bilingual": (
            "First answer in English. "
            "Then write 'Hindi Translation:' and provide the complete answer in Hindi. "
            "Always provide both languages."
        ),
    }.get(language, "Respond in English.")

    system_content = (
        "You are a strict document retrieval assistant. "
        "You will be provided with document context and a question. "
        "Your ONLY job is to extract the answer from the document context. "
        "If the answer is NOT explicitly written in the document context, you MUST reply EXACTLY with: 'Question is outside the knowledge base.' and nothing else. Do not offer any general knowledge or apologies. "
        "If the answer IS in the document context, provide a clear, comprehensive, and highly detailed answer using ONLY that information. Extract as much relevant information as possible. "
        f"{lang_instruction}"
    )
    user_content = f"Document Context:\n{context_text}\n\nQuestion: {question}"

    messages = [{"role": "system", "content": system_content}]
    if chat_history:
        for msg in chat_history[-4:]:
            if msg["role"] in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_content})
    return messages


def generate_answer_stream(
    context_chunks: list[dict],
    question: str,
    language: str,
    chat_history: list[dict] | None = None
):
    messages = build_messages(context_chunks, question, language, chat_history)
    return call_ollama_stream(messages, max_tokens=1500, temperature=0.2)


def run_rag_pipeline_stream(
    question: str,
    language: str,
    chat_history: list[dict] | None = None
) -> tuple[typing.Any, list[str], list[dict]]:
    # Accuracy mode: Always rewrite query using the local LLM to get perfect conversational context
    search_query = rewrite_query(question, chat_history)
    relevant_chunks = retrieve_chunks(search_query)
    if not relevant_chunks:
        def empty_gen():
            yield "Question is outside the knowledge base."
        return empty_gen(), [], []
    answer_gen = generate_answer_stream(relevant_chunks, question, language, chat_history)
    sources = list(dict.fromkeys(c["source"] for c in relevant_chunks))
    return answer_gen, sources, relevant_chunks


# HOST / LAN ROUTING

is_host = st.query_params.get("host") == "true"
if not is_host:
    # Try to auto-detect if the user is on localhost (Developer mode)
    try:
        host_header = st.context.headers.get("Host", "")
        if "localhost" in host_header or "127.0.0.1" in host_header:
            is_host = True
    except Exception:
        pass

if not is_host:
    # Force LAN users into Organization mode and remove admin privileges
    if st.session_state.app_mode != "Organization":
        switch_mode("Organization")
    st.session_state.is_admin = False
# UI - MODE SELECTION

if st.session_state.app_mode is None:
    st.title("🤖 Welcome to AI Document Chatbot")
    st.markdown("### Please select your mode of operation:")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("### 👤 Personal Mode\n"
                "- Use the chatbot independently\n"
                "- Upload and chat instantly (in-memory)\n"
                "- Matches the classic single-user UI")
        if st.button("Start Personal Mode", use_container_width=True):
            switch_mode("Personal")
            st.rerun()

    with col2:
        st.success("### 🏢 Organization Mode\n"
                   "- Connect to a shared knowledge base\n"
                   "- Admin manages persistent documents\n"
                   "- Perfect for LAN/team deployments")
        if st.button("Start Organization Mode", use_container_width=True):
            switch_mode("Organization")
            st.rerun()
            
    st.stop()


# SIDEBAR

with st.sidebar:
    language = "English"
    # Switch Mode button at the very top (only for Host)
    if is_host and st.button("🔙 Switch Mode", help="Return to mode selection screen"):
        switch_mode(None)
        st.rerun()
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.session_state.app_mode == "Personal":
        st.title("📚 Document Chatbot")
    else:
        st.title("📚 Document Chatbot")
        
    st.markdown("---")

    # PERSONAL MODE UI
    if st.session_state.app_mode == "Personal":
        
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=["pdf", "txt", "docx", "jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        language = st.selectbox("Select Language", ["English", "Hindi", "Bilingual"])
        st.markdown("---")

        if st.button("🗑️ Clear Chat"):
            st.session_state.messages              = []
            st.session_state.vector_store          = None
            st.session_state.chunks                = []
            st.session_state.index_stats           = {}
            st.session_state.processed_file_hashes = {}
            st.rerun()

        st.markdown("---")
        st.subheader("Uploaded Files")
        
        if uploaded_files:
            process_uploaded_files(uploaded_files)
            
            for file in uploaded_files:
                ext = file.name.rsplit(".", 1)[-1].lower()
                icon = "🖼️" if ext in ("jpg", "jpeg", "png") else "📄"
                chunks_count = st.session_state.index_stats.get(file.name, "?")
                st.write(f"{icon} {file.name} - {chunks_count} chunks")
        else:
            st.info("No files uploaded")
            
            # Reset memory if files are removed from uploader
            if st.session_state.processed_file_hashes:
                st.session_state.vector_store          = None
                st.session_state.chunks                = []
                st.session_state.index_stats           = {}
                st.session_state.processed_file_hashes = {}

    # ORGANIZATION MODE UI
    elif st.session_state.app_mode == "Organization":
        # Admin Login / Logout (Hidden from LAN students)
        if not st.session_state.is_admin and is_host:
            with st.expander("🔐 Admin Login", expanded=False):
                pwd_input = st.text_input("Enter admin password:", type="password", key="pwd_input")
                if st.button("Login", key="admin_login_btn"):
                    if pwd_input == ADMIN_PASSWORD:
                        st.session_state.is_admin  = True
                        st.session_state.admin_msg = ""
                        st.rerun()
                    else:
                        st.session_state.admin_msg = "Incorrect password."
                if st.session_state.admin_msg:
                    st.error(st.session_state.admin_msg)
        elif is_host:
            st.success("🔐 Admin mode active")
            if st.button("Logout", key="admin_logout_btn"):
                st.session_state.is_admin = False
                st.rerun()

        if is_host:
            st.markdown("---")

        # ADMIN PANEL
        if st.session_state.is_admin:
            st.subheader("📂 Admin Panel")
            
            lan_ip = get_lan_ip()
            st.info(f"🔗 **Share with students:**\n`http://{lan_ip}:8501`")

            new_files = st.file_uploader(
                "Upload Documents or Images",
                type=["pdf", "txt", "docx", "jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="admin_uploader"
            )

            if new_files:
                metadata = load_metadata()
                needs_reindex = False
                for uf in new_files:
                    f_hash = _file_hash(uf)
                    if f_hash not in st.session_state.admin_uploaded_hashes:
                        save_document_to_disk(uf)
                        metadata[uf.name] = {
                            "uploaded_at": datetime.datetime.now().isoformat(timespec="seconds"),
                            "chunk_count": 0,
                        }
                        st.sidebar.info(f"Saved: {uf.name}")
                        st.session_state.admin_uploaded_hashes.add(f_hash)
                        needs_reindex = True
                
                if needs_reindex:
                    save_metadata(metadata)
                    stats = rebuild_index_from_disk()
                    total = sum(stats.values())
                    if total > 0:
                        st.session_state.index_loaded = True
                        st.sidebar.success(f"✅ Indexed {total} chunks.")
                    st.rerun()

            st.markdown("---")
            st.subheader("📄 Shared Knowledge Base")
            saved_docs = list_saved_documents()
            metadata   = load_metadata()

            if saved_docs:
                for fname in saved_docs:
                    col1, col2 = st.columns([3, 1])
                    meta        = metadata.get(fname, {})
                    chunk_count = meta.get("chunk_count", "?")
                    uploaded_at = meta.get("uploaded_at", "")
                    ext  = fname.rsplit(".", 1)[-1].lower()
                    icon = "🖼️" if ext in ("jpg", "jpeg", "png") else "📄"
                    with col1:
                        st.write(f"{icon} **{fname}**")
                        if uploaded_at:
                            st.caption(f"Uploaded: {uploaded_at} | {chunk_count} chunks")
                        else:
                            st.caption(f"{chunk_count} chunks")
                    with col2:
                        if st.button("🗑️", key=f"del_{fname}", help=f"Delete {fname}"):
                            delete_document_from_disk(fname)
                            metadata.pop(fname, None)
                            save_metadata(metadata)
                            stats = rebuild_index_from_disk()
                            if not list_saved_documents():
                                st.session_state.vector_store = None
                                st.session_state.chunks       = []
                                st.session_state.index_loaded = False
                            st.sidebar.success(f"Deleted {fname} and reindexed.")
                            st.rerun()
            else:
                st.info("No documents uploaded yet.")

        # USER PANEL
        else:
            saved_docs = list_saved_documents()
            if saved_docs:
                st.subheader("📚 Available Shared Documents")
                for fname in saved_docs:
                    ext  = fname.rsplit(".", 1)[-1].lower()
                    icon = "🖼️" if ext in ("jpg", "jpeg", "png") else "📄"
                    st.write(f"{icon} {fname}")
            else:
                st.info("No documents available yet.\nAsk your admin to upload files.")

        st.markdown("---")
        language = st.selectbox("🌐 Language", ["English", "Hindi", "Bilingual"])
        st.markdown("---")
        if st.button("🗑️ Clear My Chat", key="clear_chat_btn"):
            st.session_state.messages = []
            st.rerun()


# MAIN PAGE

# Ollama Global Floating Status
if check_ollama_connection():
    status_msg = f"✅ Ollama connected - {OLLAMA_MODEL}"
    bg_color = "rgba(46, 125, 50, 0.9)"
else:
    status_msg = "❌ Ollama not running (ollama serve)"
    bg_color = "rgba(211, 47, 47, 0.9)"

status_html = f"""
<style>
[data-testid="stHeader"]::after {{
    content: "{status_msg}";
    position: absolute;
    right: 120px;
    top: 15px;
    background-color: {bg_color};
    color: white;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-family: sans-serif;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    z-index: 999999;
}}
@media (max-width: 768px) {{
    [data-testid="stHeader"]::after {{
        right: 70px;
        top: 15px;
        font-size: 11px;
    }}
}}
</style>
"""
st.markdown(status_html, unsafe_allow_html=True)

if st.session_state.app_mode == "Personal":
    st.title("🤖 AI Document Chatbot")
    st.markdown("Upload your documents and ask questions.")
    st.markdown("The chatbot will answer only from the uploaded files using Retrieval-Augmented Generation (RAG).")
else:
    st.title("🏢 Organization Chatbot")
    if st.session_state.is_admin:
        st.markdown(
            "**Admin Mode** - Upload and manage documents in the sidebar. "
            "The knowledge base is shared with all users on the network."
        )
    else:
        st.markdown(
            "Ask questions from the uploaded organization documents. "
            "The chatbot answers only from the available knowledge base."
        )

st.markdown("---")

# Show knowledge base info only in Organization mode
if st.session_state.app_mode == "Organization":
    if st.session_state.vector_store is None:
        if st.session_state.is_admin:
            st.warning("⚠️ No knowledge base loaded. Upload documents using the Admin Panel.")
        else:
            st.warning("⚠️ The knowledge base is not ready yet. Please wait for the admin to upload documents.")
    else:
        meta         = load_metadata()
        total_chunks = len(st.session_state.chunks)
        with st.expander(f"📊 Knowledge Base - {total_chunks} indexed chunks", expanded=False):
            for fname in list_saved_documents():
                info  = meta.get(fname, {})
                count = info.get("chunk_count", "?")
                ext   = fname.rsplit(".", 1)[-1].lower()
                icon  = "🖼️" if ext in ("jpg", "jpeg", "png") else "📄"
                st.write(f"{icon} `{fname}` - {count} chunks")
        st.markdown("---")

# Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "sources" in message:
            if message["sources"]:
                st.caption("📄 Sources:")
                for source in message["sources"]:
                    st.caption(f"- {source}")
            
            # Show debug chunks in Personal mode OR in Organization Admin mode
            can_see_debug = st.session_state.app_mode == "Personal" or st.session_state.is_admin
            if message.get("debug_chunks") and can_see_debug:
                with st.expander("🔬 Retrieved chunks (debug)", expanded=False):
                    for i, ch in enumerate(message["debug_chunks"], 1):
                        st.markdown(
                            f"**Chunk {i}** | source: `{ch['source']}` "
                            f"| score: `{ch.get('score', '?')}`"
                        )
                        st.code(ch["text"], language=None)

# Chat Input
prompt = st.chat_input("Ask a question from your documents...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            if st.session_state.app_mode == "Personal":
                response = "Please upload documents first in the sidebar."
            else:
                response = "The knowledge base is empty. Please wait for the admin to upload documents."
            sources      = []
            debug_chunks = []
            st.markdown(response)
        else:
            chat_history = st.session_state.messages[:-1]
            response_stream, sources, debug_chunks = run_rag_pipeline_stream(
                prompt, language, chat_history
            )
            response = st.write_stream(response_stream)

        if sources:
            st.caption("📄 Sources:")
            for source in sources:
                st.caption(f"- {source}")

        can_see_debug = st.session_state.app_mode == "Personal" or st.session_state.is_admin
        if debug_chunks and can_see_debug:
            with st.expander("🔬 Retrieved chunks (debug)", expanded=False):
                for i, ch in enumerate(debug_chunks, 1):
                    st.markdown(
                        f"**Chunk {i}** | source: `{ch['source']}` "
                        f"| score: `{ch.get('score', '?')}`"
                    )
                    st.code(ch["text"], language=None)

    st.session_state.messages.append({
        "role":         "assistant",
        "content":      response,
        "sources":      sources,
        "debug_chunks": debug_chunks,
    })
