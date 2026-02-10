# rag.py
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import os

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# load embeddings model once
_emb_model = None
def _get_emb_model():
    global _emb_model
    if _emb_model is None:
        _emb_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _emb_model

def load_faiss(index_path: str = "data/faiss_store/index.faiss",
               docs_path: str = "data/faiss_store/docs.pkl"):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"docs.pkl not found: {docs_path}")
    index = faiss.read_index(index_path)
    with open(docs_path, "rb") as f:
        docs = pickle.load(f)
    return index, docs

def retrieve(query: str, index, docs: List[Dict], top_k: int = 3):
    model = _get_emb_model()
    q_emb = model.encode([query], show_progress_bar=False)
    D, I = index.search(np.array(q_emb).astype("float32"), top_k)
    results = []
    for idx in I[0]:
        if idx < 0 or idx >= len(docs):
            continue
        results.append(docs[idx])
    return results

def build_context_from_chunks(chunks, max_chars=3500):
    """
    Combine chunk texts into a single context string up to max_chars.
    """
    out = []
    total = 0
    for c in chunks:
        t = c.get("text", "")
        if not t:
            continue
        # append until limit
        if total + len(t) > max_chars:
            # append a truncated piece if nothing added yet
            if not out:
                out.append(t[: max_chars - 100])
            break
        out.append(t)
        total += len(t)
    return "\n\n".join(out)
