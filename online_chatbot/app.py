import streamlit as st

import os
from dotenv import load_dotenv
load_dotenv()
import database as db
import shutil

# AUTHENTICATION
if "user_id" not in st.session_state:
    # Session state keeps track of variables across browser refreshes.
    st.session_state.user_id = None
    st.session_state.username = None

if st.session_state.user_id is None:
    st.markdown("<h2 style='text-align: center;'>🔐 Login to AI Document Chatbot</h2>", unsafe_allow_html=True)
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
                            st.success("Login successful!")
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
    
    st.stop() # Block the rest of the app until logged in
    
# Create user data folder
USER_DIR = os.path.join(os.path.dirname(__file__), "user_data", str(st.session_state.username))
os.makedirs(USER_DIR, exist_ok=True)


import os
from dotenv import load_dotenv
load_dotenv()

import io

import hashlib

import numpy as np




import fitz                                    # PyMuPDF  – PDF parsing (layer 1)

import pdfplumber                              # PDF fallback parser  (layer 2)

from docx import Document as DocxDocument      # python-docx – DOCX parsing




from sentence_transformers import SentenceTransformer

import faiss




from groq import Groq

from groq.types.chat import (

    ChatCompletionSystemMessageParam,

    ChatCompletionUserMessageParam,

)




# CONFIGURATION


GROQ_API_KEY     = os.environ.get("GROQ_API_KEY", "")

GROQ_MODEL       = "llama-3.3-70b-versatile"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"



CHUNK_SIZE    = 1500    # Characters per chunk — balanced for resumes & docs

CHUNK_OVERLAP = 300    # Line-aware overlap keeps context intact

TOP_K         = 6      # Retrieve 6 best chunks (quality > quantity)

SIM_THRESHOLD = 0.20   # Cosine similarity floor (L2-normed inner product)

MIN_EXTRACT_CHARS = 80 # Minimum non-whitespace chars to accept a PDF layer




# PAGE CONFIG  — must be the very first Streamlit call


st.set_page_config(

    page_title="AI Document Chatbot",

    page_icon="🤖",

    layout="wide"

)




# SESSION STATE


# Load chat history from SQLite database upon successful login
if "messages"               not in st.session_state:

    st.session_state.messages               = db.load_chat_history(str(st.session_state.username))

if "vector_store"           not in st.session_state:

    st.session_state.vector_store           = None

if "chunks"                 not in st.session_state:

    st.session_state.chunks                 = []

if "index_stats"            not in st.session_state:

    st.session_state.index_stats            = {}   # filename → chunk count

if "processed_file_hashes"  not in st.session_state:

    st.session_state.processed_file_hashes  = {}   # filename → md5 hash






# GROQ CLIENT  — defined first so every function below can safely call it




@st.cache_resource(show_spinner="Connecting to Groq…")

def get_groq_client() -> Groq:

    """Initialise and cache the Groq client (one instance per session)."""

    return Groq(api_key=GROQ_API_KEY)






# TEXT-EXTRACTION HELPERS




def _non_ws_len(text: str) -> int:

    """Return the number of non-whitespace characters in a string."""

    return len(text.replace(" ", "").replace("\n", "").replace("\t", ""))





# Extract text from PDF files using PyMuPDF (fitz) which is fast and accurate.
def extract_text_from_pdf(file_bytes: bytes) -> str:

    """

    Four-layer PDF text extraction strategy — handles text-based, resume-builder,

    and complex-layout PDFs. Returns empty string only if all layers fail

    (i.e. the PDF is truly image-based / scanned).



    Layer 1 – PyMuPDF plain text   : fastest; works for standard PDFs.

    Layer 2 – PyMuPDF blocks       : better for multi-column / structured layouts.

    Layer 3 – PyMuPDF words        : last-resort character reconstruction.

    Layer 4 – pdfplumber           : handles stylised resume PDFs (Canva, Zety,

                                     Novoresume, etc.) that confuse PyMuPDF.

    """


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




    # Best at resume-builder PDFs (Canva, Zety, Novoresume, Resume.io, etc.)

    # which encode text as vector paths, confusing PyMuPDF's text layer.

    try:

        parts = []

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:

            for page in pdf.pages:

                # extract_text() with layout=True preserves column order

                page_text = page.extract_text(layout=True) or ""

                if not page_text.strip():

                    # Fallback within pdfplumber: word-bbox extraction

                    words_list = page.extract_words()

                    page_text  = " ".join(w["text"] for w in words_list)

                parts.append(page_text)

        result = "\n".join(parts)

        if _non_ws_len(result) >= MIN_EXTRACT_CHARS:

            return result

    except Exception:

        pass



    # All layers exhausted — PDF is image-based

    return ""





# Parse Word documents by reading the paragraphs using python-docx.
def extract_text_from_docx(file_bytes: bytes) -> str:

    """Extract full text from a DOCX including tables."""

    doc  = DocxDocument(io.BytesIO(file_bytes))

    parts: list[str] = []



    # Paragraphs

    for para in doc.paragraphs:

        if para.text.strip():

            parts.append(para.text.strip())



    # Tables (important for structured resumes)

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

    uploaded_file.seek(0)          # Always reset stream before reading

    data = uploaded_file.read()



    if ext == "pdf":

        return extract_text_from_pdf(data)

    elif ext == "docx":

        return extract_text_from_docx(data)

    elif ext == "txt":

        return extract_text_from_txt(data)

    return ""






# CHUNKING  — line-aware sliding window




# Split large documents into smaller chunks (e.g., 500 words).
# This ensures we do not exceed the LLM context limit and improves search accuracy.
def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int    = CHUNK_OVERLAP,
) -> list[dict]:
    # Split large documents into smaller chunks (e.g., 500 words).
    # This ensures we do not exceed the LLM context limit and improves search accuracy.
    chunks: list[dict] = []
    
    text = "\\n".join(line.strip() for line in text.split("\\n") if line.strip())
    
    start = 0
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            break_point = text.rfind("\\n", start, end)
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
        if start < 0 or end <= start:
            break
            
    return chunks






# EMBEDDINGS




@st.cache_resource(show_spinner="Loading embedding model…")

def load_embedding_model() -> SentenceTransformer:

    """Load the Sentence-Transformers model once and cache it."""

    return SentenceTransformer(EMBED_MODEL_NAME)





# Convert text chunks into numerical vectors (embeddings) using a lightweight open-source model.
def embed_texts(texts: list[str]) -> np.ndarray:

    """

    Encode texts → L2-normalised float32 vectors.

    Normalisation makes FAISS IndexFlatIP equivalent to cosine similarity.

    """

    model      = load_embedding_model()

    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

    norms      = np.linalg.norm(embeddings, axis=1, keepdims=True)

    norms      = np.where(norms == 0, 1, norms)

    return (embeddings / norms).astype("float32")






# FAISS INDEX




# Build a FAISS vector database. FAISS performs extremely fast similarity search
# over dense vectors, allowing us to find the most relevant chunks instantly.
def build_index(chunks: list[dict]) -> None:

    """Embed all chunks and build a fresh FAISS IndexFlatIP."""

    if not chunks:

        return

    texts      = [c["text"] for c in chunks]

    embeddings = embed_texts(texts)

    dim        = embeddings.shape[1]

    index      = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    st.session_state.vector_store = index

    st.session_state.chunks       = list(chunks)






# DOCUMENT PROCESSING




def _file_hash(uf) -> str:

    """Fast content-fingerprint: MD5 of filename + file size."""

    return hashlib.md5(f"{uf.name}_{uf.size}".encode()).hexdigest()





def process_uploaded_files(uploaded_files: list) -> None:

    """

    Detects added / removed files by comparing MD5 fingerprints.

    On any change: clears the index completely and rebuilds from scratch

    to guarantee absolute index ↔ chunk-list alignment in FAISS.

    """

    # Build fingerprint map for what is currently in the uploader widget

    current_hashes: dict[str, str] = {}

    for uf in uploaded_files:

        try:

            current_hashes[uf.name] = _file_hash(uf)

        except Exception:

            continue



    # Compare with what was indexed last run

    if current_hashes == st.session_state.processed_file_hashes:

        return   # Nothing changed — skip re-indexing




    st.session_state.vector_store          = None

    st.session_state.chunks                = []

    st.session_state.index_stats           = {}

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






# QUERY REWRITING  — LLM-powered, called AFTER get_groq_client() is defined




def rewrite_query(query: str) -> str:

    """

    Expands short / abbreviated queries using the LLM for better embedding

    recall.  Only fires for queries with ≤ 4 words to avoid latency on

    longer, already-descriptive questions.



    Examples:

        "name"   → "What is the full name of the person in this document"

        "skills" → "List all technical and professional skills mentioned"

        "oops"   → "Object Oriented Programming concepts and principles"

    """

    if len(query.split()) > 4:

        return query   # Long query — no expansion needed



    system_msg: ChatCompletionSystemMessageParam = {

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

    user_msg: ChatCompletionUserMessageParam = {

        "role": "user",

        "content": f"Expand this search query: {query}",

    }



    try:

        client     = get_groq_client()

        completion = client.chat.completions.create(

            model=GROQ_MODEL,

            messages=[system_msg, user_msg],

            temperature=0.0,    # Deterministic

            max_tokens=40,

        )

        expanded = completion.choices[0].message.content or query

        return expanded.strip().strip("'\"")

    except Exception:

        return query   # Safe fallback: use original query






# RETRIEVAL




# Search the FAISS index for the top K chunks most semantically similar to the user's query.
def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:

    """

    1. Rewrites short queries via LLM for better semantic coverage.

    2. Wraps the query in a retrieval-optimised sentence frame.

    3. Searches FAISS and filters by SIM_THRESHOLD.

    """

    if st.session_state.vector_store is None or not st.session_state.chunks:

        return []



    # Step 1: Expand short / abbreviated queries

    expanded = rewrite_query(query)



    # Step 2: Frame the query to align embedding space with document content

    framed = f"Relevant information, details, or sections concerning: {expanded}"



    # Step 3: Embed + search

    q_embed         = embed_texts([framed])

    scores, indices = st.session_state.vector_store.search(q_embed, top_k)



    results: list[dict] = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:

            continue

        if float(score) < SIM_THRESHOLD:

            continue

        chunk          = st.session_state.chunks[idx].copy()

        chunk["score"] = round(float(score), 4)

        results.append(chunk)



    return results






# ANSWER GENERATION




def build_messages(

    context_chunks: list[dict],

    question: str,

    language: str,

    chat_history: list[dict],

) -> list[ChatCompletionSystemMessageParam | ChatCompletionUserMessageParam]:

    """

    Constructs the typed message list for the Groq chat-completions API.

    The system prompt permits intelligent synthesis (combining, rephrasing)

    while strictly prohibiting hallucination.

    """

    context_text = "\n\n---\n\n".join(

        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks

    )



    lang_instruction = {

        "English":   "Respond in English.",

        "Hindi":     "Respond in Hindi (Devanagari script).",

        "Bilingual": "Respond in both English and Hindi.",

    }.get(language, "Respond in English.")



    system_content = (

        "You are an intelligent document analysis assistant. "

        "Answer the user's question by synthesizing information from the provided document context. "

        "You MAY combine, rephrase, and extract values from the context to form a complete answer. "

        "You MUST NOT use any knowledge outside the provided context. "

        "Do NOT supplement your answer with outside knowledge. If the context is incomplete (e.g., mentions only 3 items instead of a requested 5), state ONLY what is in the context and DO NOT guess or pull from your training data. "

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



    system_msg: ChatCompletionSystemMessageParam = {

        "role": "system",

        "content": system_content,

    }

    user_msg: ChatCompletionUserMessageParam = {

        "role": "user",

        "content": user_content,

    }

    messages: list[ChatCompletionSystemMessageParam | ChatCompletionUserMessageParam] = [system_msg]

    if chat_history:

        recent_history = chat_history[-4:]

        for msg in recent_history:

            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append(user_msg)

    return messages





# Send the retrieved context and user query to the Groq LLM API to generate a final answer.
def generate_answer(

    context_chunks: list[dict],

    question: str,

    language: str,

    chat_history: list[dict],

) -> str:

    """Call Groq and return the answer text. Returns error string on failure."""

    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":

        return "⚠️ Groq API key is not configured. Set the GROQ_API_KEY environment variable."



    try:

        client     = get_groq_client()

        messages   = build_messages(context_chunks, question, language, chat_history)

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

    """

    Full pipeline: retrieve → (out-of-domain check) → generate.

    Returns (answer, source_names, retrieved_chunks).

    """

    relevant_chunks = retrieve_chunks(question)



    if not relevant_chunks:

        return "Question is outside the knowledge base.", [], []



    answer  = generate_answer(relevant_chunks, question, language, chat_history)

    sources = list(dict.fromkeys(c["source"] for c in relevant_chunks))



    return answer, sources, relevant_chunks






# STREAMLIT UI  — original structure preserved exactly





with st.sidebar:



    st.title("📚 Document Chatbot")

    st.markdown(f"👤 Logged in as: **{st.session_state.username}**")

    if st.button("Sign Out"):

        st.session_state.user_id = None

        st.session_state.username = None

        st.rerun()

    st.markdown("---")



    uploaded_files = st.file_uploader(

        "Upload Documents",

        type=["pdf", "txt", "docx"],

        accept_multiple_files=True

    )



    language = st.selectbox(

        "Select Language",

        ["English", "Hindi", "Bilingual"]

    )



    st.markdown("---")



    if st.button("🗑️ Clear Chat"):

        db.clear_chat_history(str(st.session_state.username))

        st.session_state.messages               = []

        st.session_state.vector_store           = None

        st.session_state.chunks                 = []

        st.session_state.index_stats            = {}

        st.session_state.processed_file_hashes  = {}

        st.rerun()



    st.markdown("---")



    st.subheader("Uploaded Files")

    if uploaded_files:

        st.success(f"{len(uploaded_files)} document(s) uploaded")

        # Process each uploaded file securely in the user's private directory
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

        st.session_state.vector_store          = None

        st.session_state.chunks                = []

        st.session_state.index_stats           = {}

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




for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])



        if message["role"] == "assistant" and "sources" in message:

            if message["sources"]:

                st.caption("📄 Sources:")

                for source in message["sources"]:

                    st.caption(f"- {source}")



            # Collapsible debug panel per answer

            if message.get("debug_chunks"):

                with st.expander("🔬 Retrieved chunks (debug)", expanded=False):

                    for i, ch in enumerate(message["debug_chunks"], 1):

                        st.markdown(

                            f"**Chunk {i}** | source: `{ch['source']}` "

                            f"| score: `{ch.get('score', '?')}`"

                        )

                        st.code(ch["text"], language=None)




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

                response, sources, debug_chunks = run_rag_pipeline(prompt, language, chat_history)

            else:

                response     = "❌ Please upload at least one document before asking questions."

                sources      = []

                debug_chunks = []



        st.markdown(response)



        if sources:

            st.caption("📄 Sources:")

            for source in sources:

                st.caption(f"- {source}")



        if debug_chunks:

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
    db.save_chat_message(str(st.session_state.username), "assistant", response, sources, debug_chunks)
