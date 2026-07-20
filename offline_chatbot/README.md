# 🤖 AI Document Chatbot (Offline & Portable Edition)

This is a 100% offline, privacy-first Retrieval-Augmented Generation (RAG) Chatbot. It allows users to upload documents (PDF, Word, Images) and ask intelligent questions about them without ever sending data to the internet. 

---

## 💾 Download the Full Portable Version

> [!IMPORTANT]
> **GitHub only contains the source code!** Because the bundled AI models (LLaMA-3.2) and the portable Python environment are several gigabytes in size, they cannot be hosted on GitHub.

🎥 **[Watch the Full Demo Video on Google Drive Here!](https://drive.google.com/file/d/1V3bax0UJP_mISJtqPT12m1b2j141wHrM/view?usp=sharing)**

To download the **complete, ready-to-run** portable version (which requires zero installation), please download the bundled ZIP file from Google Drive:

🔗 **[DOWNLOAD FULL PORTABLE CHATBOT (Google Drive) -> https://drive.google.com/drive/folders/1H04YyYrxpmBoBIg45ETpbGOAjp0ygudN?usp=sharing]**

Once downloaded, simply extract the ZIP file to your USB drive or local computer and double-click `Run_Portable_Chatbot.bat`.

---

## 🔒 Two Unique Modes

When you open the application, you can choose between two modes:

1. **Personal Mode (Ephemeral)**
   - Designed for quick, personal research. 
   - Uploaded documents are processed purely in-memory.
   - When you switch modes or close the app, your documents and chat history are **instantly deleted**. No trace is left behind.

2. **Organization Mode (Persistent & LAN)**
   - Designed for teams, classrooms, or persistent study sessions.
   - Requires an **Admin Password** (`admin123`) to enter.
   - Uploaded documents are permanently indexed into a local FAISS Vector Database on the host computer.
   - The chatbot acts as a **LAN Server**, meaning multiple users on the same Wi-Fi network can connect to the host computer's IP address and chat with the centralized document knowledge base.

---

## 🚀 How to Run the Chatbot

Depending on your computer setup, there are two ways to launch the chatbot.

### Method 1: The Zero-Install Portable Mode (Recommended for USB/Pendrives)
**Best for:** Guest PCs, Laptops with 0 programming knowledge, or running directly from a USB stick.

We have bundled the entire AI Engine (`ollama.exe`), the 2GB Neural Network (`llama3.2:3b`), and a completely standalone Python operating system directly into this folder.

1. Double click **`Run_Portable_Chatbot.bat`**.
2. Wait a few seconds for the AI Brain to wake up.
3. The Chatbot will automatically open in your web browser. 

*Note: This method requires absolutely **zero** software installation. When you close the terminal window, everything shuts down and leaves zero trace on the host computer.*

### Method 2: The LAN Server Developer Mode
**Best for:** Developers or host machines that already have Python and Ollama installed natively.

If you are running this on your personal development computer, you can use the standard LAN Server launcher:

1. Ensure **Ollama** is running in your system tray.
2. Ensure you have activated your Python virtual environment or Anaconda environment (e.g., `conda activate torch_env`).
3. Install the dependencies by running: `pip install -r requirements.txt`
4. Double click **`start.bat`**.
5. The terminal will generate a Local IP Address (e.g. `http://192.168.1.5:8501`).
6. Anyone on your local Wi-Fi can type that address into their phone or laptop to use the chatbot!

---

## 📁 Folder Structure Requirements

Depending on which method you use, the application requires different files to be present in the folder.

### For Portable Mode (Method 1)
If you are copying this to a Pendrive for a 0-Install setup, you **must** include the bundled software engines:
```text
offline_chatbot/
├── Run_Portable_Chatbot.bat  (The Launcher)
├── app.py                    (The Source Code)
├── local_models/             (Bundled Embedding Model)
├── ollama.exe                (Bundled AI Engine)
├── ollama_models/            (Bundled LLaMA 3.2 Brain)
└── python_portable/          (Bundled Python OS & Libraries)
```

### For Developer Mode (Method 2)
If you already have Python and Ollama installed on your PC, you do not need the heavy bundled software. You only need the source code:
```text
offline_chatbot/
├── start.bat                 (The LAN Launcher)
├── app.py                    (The Source Code)
├── requirements.txt          (The Python Libraries List)
└── local_models/             (Bundled Embedding Model)
```

---

## 🏗️ Architecture & Tech Stack
* **LLM Provider:** Local Ollama (`llama3.2:3b`)
* **Embedding Model:** SentenceTransformers (`paraphrase-multilingual-MiniLM-L12-v2`)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Frontend UI:** Streamlit
* **Document Parsing:** PyMuPDF, python-docx, easyocr
