import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

def query_faiss(query, top_k=3):
    # load index + metadata
    index = faiss.read_index("data/faiss_store/index.faiss")
    with open("data/faiss_store/docs.pkl", "rb") as f:
        chunks = pickle.load(f)

    # embed query
    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = model.encode([query])

    D, I = index.search(np.array(q_emb), top_k)

    results = []
    for idx in I[0]:
        results.append(chunks[idx])
    return results

if __name__ == "__main__":
    q = "Explain the bias-variance tradeoff"
    results = query_faiss(q, top_k=3)

    for i, r in enumerate(results, 1):
        print(f"\nResult {i} [Book: {r['metadata']['source']} | Page: {r['metadata']['page']} | Chunk: {r['metadata']['chunk_id']}]")
        print(r['text'][:400] + "...")
