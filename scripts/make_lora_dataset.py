import json
import random
import pickle

# Load your chunked data
with open("data/faiss_store/docs.pkl", "rb") as f:
    chunks = pickle.load(f)

# For each chunk, generate synthetic Q&A pairs
def make_qa_from_chunk(text):
    # Simple placeholder – you can use GPT later to expand this
    return {
        "instruction": f"Explain this concept in simple terms: {text[:200]}...",
        "input": "",
        "output": f"{text[:400]}..."
    }

dataset = [make_qa_from_chunk(c["text"]) for c in random.sample(chunks, 3000)]
print(f"✅ Created {len(dataset)} synthetic training samples")

# Save dataset
with open("data/lora_train.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)
