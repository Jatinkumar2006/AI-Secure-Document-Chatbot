# 🛡️ AI-Powered Secure Document Chatbot (Dual-Engine RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-red)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![Groq](https://img.shields.io/badge/Groq-Cloud%20LLM-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-green)

This repository contains the complete source code and technical documentation for the **AI-Powered Secure Document Chatbot**, developed as part of a Summer Internship project at **DRDO (Defence Research and Development Organisation)**.

🎥 **[Watch the Full Demo Video on Google Drive Here!](https://drive.google.com/file/d/1V3bax0UJP_mISJtqPT12m1b2j141wHrM/view?usp=sharing)**

This system is an advanced **Retrieval-Augmented Generation (RAG)** application that allows users to upload complex documents (PDFs, Word files, and Images) and query them in natural language (English & Hindi). To accommodate the strict security requirements of defence laboratories, the project is split into two distinct engines.

---

## 🚀 The Dual-Engine Architecture

Because classified environments cannot rely on cloud APIs, this project was engineered with two distinct operational modes:

### 1. ☁️ Online Mode (High-Speed Cloud)
Located in the `online_chatbot/` directory, this version is designed for unclassified research where speed and high-level reasoning are prioritized.
* **LLM Provider:** Groq API (LLaMA-3 70B)
* **Authentication:** Supabase (PostgreSQL)
* **Vector DB:** FAISS (Local)
* **Embedding Model:** `paraphrase-multilingual-MiniLM-L12-v2`

### 2. 📴 Offline Mode (Air-Gapped & Portable)
Located in the `offline_chatbot/` directory, this version is designed for strictly classified, air-gapped environments. It is a completely **zero-install, portable system** capable of running directly from a USB flash drive on standard Windows hardware. 
* **LLM Provider:** Local Ollama (`llama3.2:3b`) running entirely on CPU.
* **Authentication:** SHA-256 Hashed Local Admin.
* **Network Status:** 100% Offline (Streamlit telemetry & HuggingFace Hub disabled).
* **Multi-User:** Supports binding to `0.0.0.0` to act as an offline LAN server.

---

## ✨ Core Features

* **Multi-Modal Document Ingestion:** Supports `.pdf`, `.docx`, `.txt`, and image formats (`.png`, `.jpg`).
* **Offline Optical Character Recognition (OCR):** Uses a 5-layer extraction fallback, utilizing `EasyOCR` to read text from scanned images without internet access.
* **Context-Aware Conversational Memory:** Intercepts short follow-up questions (e.g., "explain it in detail") and utilizes the LLM to rewrite them based on chat history before querying the vector database.
* **Strict Anti-Hallucination:** Prompt engineering strictly prevents the LLMs from inventing answers. If the context is missing, it explicitly outputs: *"Question is outside the knowledge base."*
* **Bilingual Support:** Natively maps Hindi and English text to a shared vector space, allowing users to query English documents in Devanagari script.

---

## 💾 Download the Full Portable Version (Offline Mode)

> [!IMPORTANT]  
> **This GitHub repository only contains the source code!** Because the bundled AI models (`llama3.2:3b`) and the portable Python operating system are over 2GB in size, they cannot be hosted on GitHub.

To download the **complete, ready-to-run** portable version of the Offline Chatbot (which requires absolutely zero installation), please download the bundled ZIP file from Google Drive:

🔗 **[DOWNLOAD FULL PORTABLE CHATBOT (Google Drive)](https://drive.google.com/drive/folders/1H04YyYrxpmBoBIg45ETpbGOAjp0ygudN?usp=sharing)**

1. Download the ZIP file from the link above.
2. Extract the folder to your USB drive or local computer.
3. Double-click `Run_Portable_Chatbot.bat`.

---

## 📁 Repository Structure

```text
AI-Secure-Document-Chatbot/
│
├── online_chatbot/         # Source code for the Cloud-based Groq version
├── offline_chatbot/        # Source code for the Air-gapped Portable version
│
├── report/                 # Rendered Mermaid Architecture flowcharts (.png)
├── SRS.md                  # Software Requirements Specification (IEEE 830)
├── STP.md                  # Software Test Plan
├── Internship_Report.md    # The full DRDO Technical Training Report
└── README.md               # You are here!
```

---

## 📚 Technical Documentation

For an in-depth understanding of the chunking strategies, the `rfind` heuristic logic, infinite-loop patches, and the multi-user Local Area Network (LAN) deployment architectures, please refer to the formal academic documentation included in the root of this repository:

* 📄 **[Software Requirements Specification (SRS)](SRS.md)**
* 📄 **[Software Test Plan (STP)](STP.md)**
* 📄 **[Full Internship Report](Internship_Report.md)**

---
*Developed by Jatin Kumar - B.Tech AI & Data Science (MBM University)*
