# 🤖 AI Document Chatbot (Online Version)

An intelligent, cloud-ready document analysis chatbot built with Streamlit, Groq (LLaMA 3), and FAISS. This application allows users to upload their documents (PDF, DOCX, TXT) and ask questions about them using Advanced Retrieval-Augmented Generation (RAG).

## ✨ Key Features

*   **User Authentication System:** Secure Login and Registration portal. Every user gets a private workspace.
*   **Isolated File Storage:** Uploaded documents are securely saved to individual user folders (`user_data/{username}`). User A can never access User B's files.
*   **Conversational Memory:** The AI remembers the context of the conversation. You can ask follow-up questions without needing to repeat yourself.
*   **Lightning Fast Inference:** Powered by the **Groq API** (running LLaMA 3), delivering near-instant text generation.
*   **Multilingual Support:** Ask questions and get answers in English, Hindi, or a Bilingual mix.
*   **Smart Query Rewriting:** The RAG pipeline automatically expands short queries using an LLM to find better semantic matches in the vector database.

## 🛠️ Technology Stack

*   **Frontend UI:** [Streamlit](https://streamlit.io/)
*   **LLM Provider:** [Groq](https://groq.com/) API
*   **Embeddings:** `SentenceTransformers` (`all-MiniLM-L6-v2`)
*   **Vector Database:** FAISS (Facebook AI Similarity Search)
*   **Database:** SQLite (for User Credentials & Persistent Chat History)
*   **Document Parsing:** `PyMuPDF` (PDFs), `python-docx` (Word Docs)

## 🚀 How to Run Locally

### 1. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```
*(If you don't have a requirements file, install: `streamlit groq sentence-transformers faiss-cpu pymupdf python-docx numpy`)*

### 2. Set your Groq API Key (using a .env file)
To keep your API key secure, this project uses a `.env` file. 
1. Create a new file in this folder named exactly `.env` (with no filename before the dot).
2. Open the `.env` file and paste your Groq API key inside it like this:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```
*(The `.gitignore` file will ensure your `.env` file is never accidentally uploaded to GitHub).*

### 3. Start the Server
Navigate to this folder in your terminal and run:
```bash
streamlit run app.py
```


## 📖 User Manual (How to Use)

Welcome to the AI Document Chatbot! Once the server is running, follow these steps to get the most out of your assistant:

### Step 1: Create an Account
1. Open the web interface (usually `http://localhost:8501`).
2. You will be greeted by the **Login Portal**.
3. Click the **"Sign Up"** tab. Choose a unique username and password.
4. Once registered, switch back to the **"Sign In"** tab to log in. Your credentials are now safely stored in the local database!

### Step 2: Upload Documents
1. Look at the left sidebar. You will see an **"Upload Documents"** section.
2. Drag and drop (or browse for) your `.pdf`, `.docx`, or `.txt` files.
3. You can upload multiple files at once. The AI will instantly read, chunk, and index them into a secure FAISS vector database stored under your specific username.
4. *Note: You can remove files by clicking the 'X' next to them in the sidebar. This will instantly wipe them from your index.*

### Step 3: Ask Questions!
1. Go to the chat input box at the bottom of the screen.
2. Ask any question related to the documents you uploaded (e.g., *"What is the main conclusion of the Q3 report?"*).
3. The AI will search your documents, extract the exact context, and stream back an answer using **LLaMA 3**.
4. **Conversational Memory:** You can ask follow-up questions! For example, if you ask *"What is the budget?"* and it answers, you can follow up with *"Can you break that down by department?"* without needing to mention "the budget" again.

### Step 4: Language Selection
1. In the sidebar, you can select your preferred output language (**English, Hindi, or Bilingual**).
2. The AI will intelligently translate and synthesize its answers based on your selection, even if the original document is in a different language!

### Step 5: Managing Your Chat
*   **Clear Chat:** If the conversation gets too long or you want to start fresh, click the **"🗑️ Clear Chat"** button in the sidebar. This wipes the chat history from your screen and from the database.
*   **Sign Out:** When you are done, click **"Sign Out"** in the sidebar to securely lock your workspace.

## ☁️ Deployment Notes

This application is ready to be deployed to platforms like **Streamlit Community Cloud**, **Render**, or **AWS**.

**Important note on Free-Tier Hosting (Serverless environments):**
If you deploy this app on a free platform that puts the server to "sleep" (like Streamlit Community Cloud), the hosting provider will wipe the temporary hard drive when the server wakes up. 
Because this app uses a local SQLite database (`chatbot.db`) and local folders (`user_data/`), **all user accounts, chat histories, and uploaded PDFs will be deleted whenever the server sleeps.**

This is perfectly acceptable for a portfolio project, internship showcase, or a live demo! However, if you plan to scale this for a real startup, you should migrate the SQLite database to a cloud database (like PostgreSQL/Supabase) and store files in an AWS S3 Bucket.
