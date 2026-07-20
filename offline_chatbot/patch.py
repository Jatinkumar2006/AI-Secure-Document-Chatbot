import sys

def patch_file():
    with open("app.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    # 1. Update the RAG prompt for more detailed answers
    old_prompt = '"If the answer IS in the document context, provide a clear, direct answer using ONLY that information. "'
    new_prompt = '"If the answer IS in the document context, provide a clear, comprehensive, and highly detailed answer using ONLY that information. Extract as much relevant information as possible. "'
    content = content.replace(old_prompt, new_prompt)

    # 2. Increase max tokens
    old_tokens = 'call_ollama_stream(messages, max_tokens=1024, temperature=0.2)'
    new_tokens = 'call_ollama_stream(messages, max_tokens=1500, temperature=0.2)'
    content = content.replace(old_tokens, new_tokens)

    # 3. Update conversational memory logic
    old_memory = '''def run_rag_pipeline_stream(
    question: str,
    language: str,
    chat_history: list[dict] | None = None
):
    chunks = retrieve_chunks(question)'''

    new_memory = '''def run_rag_pipeline_stream(
    question: str,
    language: str,
    chat_history: list[dict] | None = None
):
    search_query = question
    if chat_history and len(question.split()) < 6:
        for msg in reversed(chat_history):
            if msg["role"] == "user":
                search_query = f"{msg['content']} {question}"
                break
    chunks = retrieve_chunks(search_query)'''

    if old_memory in content:
        content = content.replace(old_memory, new_memory)
    else:
        print("Error: Could not find old_memory block")

    with open("app.py", "w", encoding="utf-8") as f:
        f.write(content)
        
    print("Patch successfully applied!")

if __name__ == "__main__":
    patch_file()
