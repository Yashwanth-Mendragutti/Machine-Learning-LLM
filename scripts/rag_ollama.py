# import faiss
# import pickle
# import numpy as np
# from sentence_transformers import SentenceTransformer
# import subprocess

# def load_faiss():
#     index = faiss.read_index("data/faiss_store/index.faiss")
#     with open("data/faiss_store/docs.pkl", "rb") as f:
#         chunks = pickle.load(f)
#     return index, chunks

# def retrieve_chunks(query, index, chunks, top_k=3):
#     model = SentenceTransformer("all-MiniLM-L6-v2")
#     q_emb = model.encode([query])
#     D, I = index.search(np.array(q_emb), top_k)
#     results = [chunks[idx] for idx in I[0]]
#     return results

# def query_ollama(query, context, model="llama3.2:3b"):
#     prompt = f"""You are a machine learning assistant. 
# Answer the question using the provided book context.

# Context:
# {context}

# Question:
# {query}

# Answer:"""

#     process = subprocess.Popen(
#         ["ollama", "run", model],
#         stdin=subprocess.PIPE,
#         stdout=subprocess.PIPE,
#         stderr=subprocess.PIPE
#     )

#     output, error = process.communicate(prompt.encode("utf-8"))

#     if error:
#         print("[ERROR]", error.decode("utf-8", errors="ignore"))
#     return output.decode("utf-8", errors="ignore").strip()

# def rag_pipeline(user_query, top_k=3):
#     index, chunks = load_faiss()
#     results = retrieve_chunks(user_query, index, chunks, top_k)
#     context = "\n\n".join([r["text"] for r in results])
#     answer = query_ollama(user_query, context)
#     return answer, results

# if __name__ == "__main__":
#     query = "Explain the difference between supervised and unsupervised learning."
#     answer, refs = rag_pipeline(query, top_k=3)

#     print("\n📘 Query:", query)
#     print("\n🤖 Answer:\n", answer)
#     print("\n🔎 Sources:")
#     for r in refs:
#         print(f" - {r['metadata']['source']} (chunk {r['metadata']['chunk_id']})")


import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import subprocess
import os

# -------------------- Load FAISS Index --------------------
def load_faiss():
    index = faiss.read_index("data/faiss_store/index.faiss")
    with open("data/faiss_store/docs.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

# -------------------- Retrieve Top Relevant Chunks --------------------
def retrieve_chunks(query, index, chunks, top_k=3):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), top_k)
    results = [chunks[idx] for idx in I[0]]
    return results

# -------------------- Query Ollama --------------------
def query_ollama(query, context, model="llama3.2:3b"):
    prompt = f"""You are an expert machine learning assistant.
Use only the provided context from textbooks to answer accurately.
If unsure, say you don't know.

Context:
{context}

Question:
{query}

Answer:"""

    process = subprocess.Popen(
        ["ollama", "run", model],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    output, error = process.communicate(prompt.encode("utf-8"))

    if error:
        print("[ERROR]", error.decode("utf-8", errors="ignore"))
    return output.decode("utf-8", errors="ignore").strip()

# -------------------- RAG Pipeline --------------------
def rag_pipeline(user_query, top_k=3):
    index, chunks = load_faiss()
    results = retrieve_chunks(user_query, index, chunks, top_k)
    context = "\n\n".join([r["text"] for r in results])
    answer = query_ollama(user_query, context)
    return answer, results

# -------------------- Interactive Chat Loop --------------------
if __name__ == "__main__":
    print("\n📚 Welcome to the Book LLM (Llama 3.2 + Vector DB) Assistant!")
    print("💬 Type your machine learning question or type 'exit' to quit.\n")

    index, chunks = load_faiss()  # Load once at startup

    while True:
        query = input("🧠 You: ").strip()
        if query.lower() in ["exit", "quit", "q"]:
            print("\n👋 Goodbye! Happy learning.")
            break

        if not query:
            continue

        results = retrieve_chunks(query, index, chunks, top_k=3)
        context = "\n\n".join([r["text"] for r in results])
        answer = query_ollama(query, context)

        print("\n🤖 Llama 3.2:\n", answer)
        print("\n🔎 Sources:")
        for r in results:
            print(f" - {r['metadata']['source']} (chunk {r['metadata']['chunk_id']})")
        print("\n" + "-" * 80 + "\n")
