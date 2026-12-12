import io
import os
import hashlib

import numpy as np
import streamlit as st
from dotenv import load_dotenv

# PAGE CONFIG — must be the very first Streamlit call
st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="🤖",
    layout="wide",
)

load_dotenv()

import database as db  # noqa: E402  (local module: users + chat history)

import pymupdf as fitz  # noqa: E402  PyMuPDF – PDF parsing (layers 1-3)
import pdfplumber  # noqa: E402  PDF fallback parser (layer 4)
from docx import Document as DocxDocument  # noqa: E402  DOCX parsing
import faiss  # noqa: E402
from groq import Groq  # noqa: E402


# CONFIGURATION
def _get_secret(name: str) -> str:
    """Read from environment first, then Streamlit secrets."""
    val = os.environ.get(name, "")
    if val:
        return val
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1500          # Characters per chunk
CHUNK_OVERLAP = 300        # Overlap keeps context intact
TOP_K = 6                  # Best chunks to retrieve
SIM_THRESHOLD = 0.20       # Cosine similarity floor
MIN_EXTRACT_CHARS = 80     # Minimum non-whitespace chars to accept a PDF layer


# AUTHENTICATION
if "user_id" not in st.session_state:
    st.session_state.user_id = None
    st.session_state.username = None

if st.session_state.user_id is None:
    st.markdown(
        "<h2 style='text-align: center;'>🔐 Login to AI Document Chatbot</h2>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        with st.container(border=True):
            tab1, tab2 = st.tabs(["Sign In", "Sign Up"])

            with tab1:
                with st.form("login_form"):
                    login_user = st.text_input("Username")
                    login_pass = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Login")
                    if submitted:
                        if db.verify_user(login_user, login_pass):
                            st.session_state.user_id = login_user
                            st.session_state.username = login_user
                            # Fresh state for this login
                            for key in ("messages", "vector_store", "chunks",
                                        "index_stats", "processed_file_hashes"):
                                st.session_state.pop(key, None)
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            with tab2:
                with st.form("signup_form"):
                    reg_user = st.text_input("Choose Username")
                    reg_pass = st.text_input("Choose Password", type="password")
                    registered = st.form_submit_button("Register")
                    if registered:
                        if reg_user and reg_pass:
                            if db.register_user(reg_user, reg_pass):
                                st.success("Registration successful! You can now log in.")
                            else:
                                st.error("Username already exists.")
                        else:
                            st.error("Please fill in both fields.")

    st.stop()  # Block the rest of the app until logged in


# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = db.load_chat_history(str(st.session_state.username))
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index_stats" not in st.session_state:
    st.session_state.index_stats = {}            # filename → chunk count
if "processed_file_hashes" not in st.session_state:
    st.session_state.processed_file_hashes = {}  # filename → hash


# GROQ CLIENT
@st.cache_resource(show_spinner="Connecting to Groq…")
def get_groq_client() -> Groq:
    """Initialise and cache the Groq client."""
    return Groq(api_key=GROQ_API_KEY)


# TEXT-EXTRACTION HELPERS
def _non_ws_len(text: str) -> int:
    """Number of non-whitespace characters in a string."""
    return len("".join(text.split()))


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Four-layer PDF text extraction.

    Layer 1 – PyMuPDF plain text
    Layer 2 – PyMuPDF blocks (multi-column layouts)
    Layer 3 – PyMuPDF words (last resort)
    Layer 4 – pdfplumber (stylised resume PDFs: Canva, Zety, etc.)

    Returns "" only if all layers fail (image-based / scanned PDF).
    """
    # Layer 1
    try:
        parts: list[str] = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                parts.append(str(page.get_text("text")))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 2
    try:
        parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                raw_blocks = page.get_text("blocks")
                blocks: list = raw_blocks if isinstance(raw_blocks, list) else []
                page_lines = [
                    b[4] for b in blocks
                    if len(b) > 4 and isinstance(b[4], str)
                ]
                parts.append("\n".join(page_lines))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 3
    try:
        parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                raw_words = page.get_text("words")
                words: list = raw_words if isinstance(raw_words, list) else []
                page_words = [
                    w[4] for w in words
                    if len(w) > 4 and isinstance(w[4], str)
                ]
                parts.append(" ".join(page_words))
        result = "\n".join(parts)
        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:
            return result
    except Exception:
        pass

    # Layer 4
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

    return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract full text from a DOCX, including tables."""
    doc = DocxDocument(io.BytesIO(file_bytes))
    parts: list[str] = []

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
    """Decode plain text (UTF-8 with Latin-1 fallback)."""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text(uploaded_file) -> str:
    """Dispatch to the correct extractor based on file extension."""
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    uploaded_file.seek(0)
    data = uploaded_file.read()

    if ext == "pdf":
        return extract_text_from_pdf(data)
    elif ext == "docx":
        return extract_text_from_docx(data)
    elif ext == "txt":
        return extract_text_from_txt(data)
    return ""


# CHUNKING — line-aware sliding window
def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split text into overlapping chunks, preferring line / sentence breaks."""
    chunks: list[dict] = []

    text = "\n".join(line.strip() for line in text.split("\n") if line.strip())

    start = 0
    while start < len(text):
        end = start + chunk_size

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

        if end >= len(text):
            break

        new_start = end - overlap
        if new_start <= start:   # guarantee forward progress
            new_start = end
        start = new_start

    return chunks


# EMBEDDINGS (fastembed / ONNX — no torch needed)
@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedding_model():
    """Load the embedding model once and cache it."""
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode texts → L2-normalised float32 vectors (cosine via inner product)."""
    model = load_embedding_model()
    embeddings = np.array(list(model.embed(texts)), dtype="float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return (embeddings / norms).astype("float32")


# FAISS INDEX
def build_index(chunks: list[dict]) -> None:
    """Embed all chunks and build a fresh FAISS IndexFlatIP."""
    if not chunks:
        return

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    st.session_state.vector_store = index
    st.session_state.chunks = list(chunks)


# DOCUMENT PROCESSING
def _file_hash(uf) -> str:
    """Fast fingerprint: MD5 of filename + size."""
    return hashlib.md5(f"{uf.name}_{uf.size}".encode()).hexdigest()


def process_uploaded_files(uploaded_files: list) -> None:
    """
    Detect added / removed files by comparing fingerprints.
    On any change, rebuild the whole index from scratch.
    """
    current_hashes: dict[str, str] = {}
    for uf in uploaded_files:
        try:
            current_hashes[uf.name] = _file_hash(uf)
        except Exception:
            continue

    if current_hashes == st.session_state.processed_file_hashes:
        return

    st.session_state.vector_store = None
    st.session_state.chunks = []
    st.session_state.index_stats = {}
    st.session_state.processed_file_hashes = current_hashes

    all_chunks: list[dict] = []

    for uf in uploaded_files:
        with st.spinner(f"📄 Extracting text from **{uf.name}**…"):
            text = extract_text(uf)

        if not text.strip():
            st.sidebar.error(
                f"❌ **{uf.name}** — no text extracted.\n\n"
                "**The PDF appears to be image-based (scanned or Canva-style).**\n\n"
                "Fix options:\n"
                "• Open in MS Word → Save As PDF\n"
                "• Open in Adobe Acrobat → Export → Word/Text\n"
                "• Paste content into a .txt file and upload that\n"
                "• Use an OCR tool (e.g. Adobe, Smallpdf, ILovePDF)"
            )
            st.session_state.index_stats[uf.name] = 0
            continue

        with st.spinner(f"🔪 Chunking **{uf.name}**…"):
            chunks = chunk_text(text, uf.name)

        all_chunks.extend(chunks)
        st.session_state.index_stats[uf.name] = len(chunks)

    if all_chunks:
        with st.spinner("🧠 Building vector index…"):
            build_index(all_chunks)
        total = sum(st.session_state.index_stats.values())
        st.sidebar.success(
            f"✅ Indexed **{total}** chunks across "
            f"**{len(uploaded_files)}** file(s)."
        )


# QUERY REWRITING
def rewrite_query(query: str) -> str:
    """
    Expand short / abbreviated queries (≤ 4 words) with the LLM for better
    embedding recall. Longer queries are returned unchanged.
    """
    if len(query.split()) > 4:
        return query

    system_msg = {
        "role": "system",
        "content": (
            "You are a search query expansion assistant for a document retrieval system. "
            "Expand the user's short keyword or abbreviation into a full, descriptive search "
            "phrase that will match relevant document sections. "
            "Examples: 'name' → 'What is the full name of the person', "
            "'skills' → 'List all technical skills and competencies', "
            "'oops' → 'Object Oriented Programming principles'. "
            "Respond with ONLY the expanded phrase. No explanation, no punctuation at the end."
        ),
    }
    user_msg = {
        "role": "user",
        "content": f"Expand this search query: {query}",
    }

    try:
        client = get_groq_client()
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[system_msg, user_msg],
            temperature=0.0,
            max_tokens=40,
        )
        expanded = completion.choices[0].message.content or query
        return expanded.strip().strip("'\"")
    except Exception:
        return query


# RETRIEVAL
def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    """Rewrite short queries, embed, search FAISS, filter by threshold."""
    if st.session_state.vector_store is None or not st.session_state.chunks:
        return []

    expanded = rewrite_query(query)
    framed = f"Relevant information, details, or sections concerning: {expanded}"

    q_embed = embed_texts([framed])
    scores, indices = st.session_state.vector_store.search(q_embed, top_k)

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if float(score) < SIM_THRESHOLD:
            continue
        chunk = st.session_state.chunks[idx].copy()
        chunk["score"] = round(float(score), 4)
        results.append(chunk)

    return results


# ANSWER GENERATION
def build_messages(
    context_chunks: list[dict],
    question: str,
    language: str,
    chat_history: list[dict],
) -> list[dict]:
    """Build the message list for the Groq chat-completions API."""
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )

    lang_instruction = {
        "English": "Respond in English.",
        "Hindi": "Respond in Hindi (Devanagari script).",
        "Bilingual": "Respond in both English and Hindi.",
    }.get(language, "Respond in English.")

    system_content = (
        "You are an intelligent document analysis assistant. "
        "Answer the user's question by synthesizing information from the provided document context. "
        "You MAY combine, rephrase, and extract values from the context to form a complete answer. "
        "You MUST NOT use any knowledge outside the provided context. "
        "Do NOT supplement your answer with outside knowledge. If the context is incomplete "
        "(e.g., mentions only 3 items instead of a requested 5), state ONLY what is in the "
        "context and DO NOT guess or pull from your training data. "
        "Do NOT say 'according to the text' or 'the document states' — just answer naturally and directly. "
        f"{lang_instruction} "
        "CRITICAL: If the context contains absolutely no information relevant to the question, "
        'respond EXACTLY with: "Question is outside the knowledge base."'
    )

    user_content = (
        f"Document Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "1. Extract and synthesize the exact information requested from the context.\n"
        "2. If the data spans multiple sections or lines, piece them together intelligently.\n"
        "3. Be concise, natural, and direct in your answer."
    )

    messages: list[dict] = [{"role": "system", "content": system_content}]
    if chat_history:
        for msg in chat_history[-4:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_content})
    return messages


def generate_answer(
    context_chunks: list[dict],
    question: str,
    language: str,
    chat_history: list[dict],
) -> str:
    """Call Groq and return the answer text, or an error string on failure."""
    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        return "⚠️ Groq API key is not configured. Set GROQ_API_KEY in the environment or Streamlit secrets."

    try:
        client = get_groq_client()
        messages = build_messages(context_chunks, question, language, chat_history)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        return completion.choices[0].message.content or ""
    except Exception as exc:
        return f"⚠️ Error calling Groq API: {exc}"


# RAG PIPELINE
def run_rag_pipeline(
    question: str,
    language: str,
    chat_history: list[dict],
) -> tuple[str, list[str], list[dict]]:
    """retrieve → out-of-domain check → generate."""
    relevant_chunks = retrieve_chunks(question)

    if not relevant_chunks:
        return "Question is outside the knowledge base.", [], []

    answer = generate_answer(relevant_chunks, question, language, chat_history)
    sources = list(dict.fromkeys(c["source"] for c in relevant_chunks))

    return answer, sources, relevant_chunks


# STREAMLIT UI
with st.sidebar:
    st.title("📚 Document Chatbot")
    st.markdown(f"👤 Logged in as: **{st.session_state.username}**")

    if st.button("Sign Out"):
        st.session_state.user_id = None
        st.session_state.username = None
        for key in ("messages", "vector_store", "chunks",
                    "index_stats", "processed_file_hashes"):
            st.session_state.pop(key, None)
        st.rerun()

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    language = st.selectbox(
        "Select Language",
        ["English", "Hindi", "Bilingual"],
    )

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):
        db.clear_chat_history(str(st.session_state.username))
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.session_state.chunks = []
        st.session_state.index_stats = {}
        st.session_state.processed_file_hashes = {}
        st.rerun()

    st.markdown("---")

    st.subheader("Uploaded Files")
    if uploaded_files:
        st.success(f"{len(uploaded_files)} document(s) uploaded")
        for file in uploaded_files:
            st.write(f"📄 {file.name}")
    else:
        st.info("No files uploaded")

    if st.session_state.index_stats:
        st.markdown("---")
        st.subheader("🔍 Index Stats")
        total_chunks = sum(st.session_state.index_stats.values())
        st.info(f"Total vectors in FAISS: **{total_chunks}**")
        for fname, count in st.session_state.index_stats.items():
            status = f"{count} chunks" if count > 0 else "❌ 0 chunks (image-based?)"
            st.write(f"📄 `{fname}` → {status}")


if uploaded_files:
    process_uploaded_files(uploaded_files)
else:
    # User removed all files via the ✕ button — clear the index
    if st.session_state.vector_store is not None:
        st.session_state.vector_store = None
        st.session_state.chunks = []
        st.session_state.index_stats = {}
        st.session_state.processed_file_hashes = {}


st.title("🤖 AI Document Chatbot")
st.markdown(
    """
    Upload your documents and ask questions.

    The chatbot will answer only from the uploaded files using
    Retrieval-Augmented Generation (RAG).
    """
)
st.markdown("---")


def _render_debug_chunks(debug_chunks: list[dict]) -> None:
    with st.expander("🔬 Retrieved chunks (debug)", expanded=False):
        for i, ch in enumerate(debug_chunks, 1):
            st.markdown(
                f"**Chunk {i}** | source: `{ch['source']}` "
                f"| score: `{ch.get('score', '?')}`"
            )
            st.code(ch["text"], language=None)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            if message["sources"]:
                st.caption("📄 Sources:")
                for source in message["sources"]:
                    st.caption(f"- {source}")

            if message.get("debug_chunks"):
                _render_debug_chunks(message["debug_chunks"])


prompt = st.chat_input("Ask a question from your documents...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    db.save_chat_message(str(st.session_state.username), "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            if uploaded_files and st.session_state.vector_store is not None:
                chat_history = st.session_state.messages[:-1]
                response, sources, debug_chunks = run_rag_pipeline(
                    prompt, language, chat_history
                )
            else:
                response = "❌ Please upload at least one document before asking questions."
                sources = []
                debug_chunks = []

        st.markdown(response)

        if sources:
            st.caption("📄 Sources:")
            for source in sources:
                st.caption(f"- {source}")

        if debug_chunks:
            _render_debug_chunks(debug_chunks)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources,
        "debug_chunks": debug_chunks,
    })
    db.save_chat_message(
        str(st.session_state.username), "assistant", response, sources, debug_chunks
    )
