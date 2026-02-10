import json
import random
import pickle
import os

# Ensure folder exists
os.makedirs("data", exist_ok=True)

# Load your chunked FAISS data
with open("data/faiss_store/docs.pkl", "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks")

def make_qa_from_chunk(text):
    return {
        "instruction": f"Explain this concept in simple terms: {text[:200]}...",
        "input": "",
        "output": f"{text[:400]}..."
    }

# Create dataset (up to 3000 samples)
sample_size = min(3000, len(chunks))
dataset = [make_qa_from_chunk(c["text"]) for c in random.sample(chunks, sample_size)]

# Save
with open("data/lora_train.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"✅ Created and saved {len(dataset)} synthetic training samples → data/lora_train.json")
