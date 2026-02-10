import os
import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

def load_chunks(chunk_file):
    chunks = []
    with open(chunk_file, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks

if __name__ == "__main__":
    # Make paths relative to the script file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    chunk_file = os.path.join(script_dir, "..", "data", "chunks.jsonl")
    out_dir = os.path.join(script_dir, "..", "data", "faiss_store")

    # Load chunks
    chunks = load_chunks(chunk_file)
    texts = [c["text"] for c in chunks]

    # Embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, show_progress_bar=True)

    # Create FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    # Save FAISS index
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, "index.faiss"))

    # Save metadata
    with open(os.path.join(out_dir, "docs.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print(f"[INFO] FAISS index created with {len(chunks)} vectors")
