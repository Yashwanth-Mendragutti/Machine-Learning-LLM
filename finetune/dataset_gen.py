import json
import random
import pickle

# Load your chunked data
with open("data/faiss_store/docs.pkl", "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks")

def make_qa_from_chunk(text):
    return {
        "instruction": f"Explain this concept in simple terms: {text[:200]}...",
        "input": "",
        "output": f"{text[:400]}..."
    }

sample_size = min(3000, len(chunks))
dataset = [make_qa_from_chunk(c["text"]) for c in random.sample(chunks, sample_size)]
print(f"✅ Created {len(dataset)} synthetic training samples")

with open("data/lora_train.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)
