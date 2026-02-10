import json
import random
import pickle
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

# =====================================================
# STEP 1 — Prepare synthetic training data
# =====================================================

with open("data/faiss_store/docs.pkl", "rb") as f:
    chunks = pickle.load(f)

# You can adjust how many samples to generate
sample_size = min(3000, len(chunks))
print(f"[INFO] Sampling {sample_size} chunks for training dataset...")

def make_qa_from_chunk(text):
    # Very simple synthetic Q&A creation — can be replaced by GPT-generated later
    return {
        "instruction": f"Explain this concept in simple terms: {text[:180]}...",
        "input": "",
        "output": f"{text[:400]}..."
    }

dataset = [make_qa_from_chunk(c["text"]) for c in random.sample(chunks, sample_size)]

# Save synthetic dataset
os.makedirs("data", exist_ok=True)
with open("data/lora_train.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"✅ Created {len(dataset)} synthetic training samples.")

# =====================================================
# STEP 2 — Load model and dataset
# =====================================================

model_name = "meta-llama/Llama-3.2-3B"
print(f"[INFO] Loading model: {model_name}")

dataset = load_dataset("json", data_files="data/lora_train.json")

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # fix pad_token warning

# =====================================================
# STEP 3 — Tokenization function
# =====================================================

def tokenize(example):
    text = (
        f"Instruction: {example['instruction']}\n"
        f"Input: {example['input']}\n"
        f"Answer: {example['output']}"
    )
    tokens = tokenizer(
        text,
        truncation=True,
        max_length=512,
        padding="max_length"
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized = dataset.map(tokenize, batched=True)

# =====================================================
# STEP 4 — Load model with 4-bit quantization (for 3050Ti)
# =====================================================

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,            # 4-bit quantization to save VRAM
    torch_dtype=torch.float16,
    device_map="auto"
)

# =====================================================
# STEP 5 — LoRA configuration
# =====================================================

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],  # Key transformer attention layers
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# =====================================================
# STEP 6 — Training configuration
# =====================================================

training_args = TrainingArguments(
    output_dir="models/lora_llama3.2_ml",
    per_device_train_batch_size=1,             # 1 to fit in 4GB VRAM
    gradient_accumulation_steps=8,             # simulates larger batch
    learning_rate=2e-4,
    num_train_epochs=1,                        # start with 1 epoch
    fp16=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
)

# =====================================================
# STEP 7 — Trainer
# =====================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    tokenizer=tokenizer,
)

# =====================================================
# STEP 8 — Train
# =====================================================

print("\n🚀 Starting LoRA fine-tuning...")
trainer.train()

# =====================================================
# STEP 9 — Save the adapter
# =====================================================

model.save_pretrained("models/lora_llama3.2_ml/adapter")
print("✅ LoRA fine-tuning complete. Adapter saved at models/lora_llama3.2_ml/adapter")
