# # # # from datasets import load_dataset
# # # # from transformers import (
# # # #     AutoTokenizer,
# # # #     AutoModelForCausalLM,
# # # #     TrainingArguments,
# # # #     Trainer,
# # # #     BitsAndBytesConfig
# # # # )
# # # # from peft import LoraConfig, get_peft_model
# # # # import torch
# # # # import os

# # # # # === Paths ===
# # # # dataset_path = "data/lora_train.json"
# # # # model_name = "meta-llama/Llama-3.2-3B"
# # # # output_dir = "models/lora_llama3.2_ml"

# # # # # === Load dataset ===
# # # # dataset = load_dataset("json", data_files=dataset_path)

# # # # # === Tokenizer ===
# # # # tokenizer = AutoTokenizer.from_pretrained(model_name)
# # # # tokenizer.pad_token = tokenizer.eos_token
# # # # tokenizer.padding_side = "right"

# # # # # === Quantization config ===
# # # # bnb_config = BitsAndBytesConfig(
# # # #     load_in_4bit=True,
# # # #     bnb_4bit_use_double_quant=True,
# # # #     bnb_4bit_quant_type="nf4",
# # # #     bnb_4bit_compute_dtype=torch.float16,
# # # # )

# # # # # === Model ===
# # # # model = AutoModelForCausalLM.from_pretrained(
# # # #     model_name,
# # # #     quantization_config=bnb_config,
# # # #     device_map="auto",
# # # #     dtype=torch.float16
# # # # )

# # # # # === LoRA configuration ===
# # # # lora_config = LoraConfig(
# # # #     r=8,
# # # #     lora_alpha=32,
# # # #     target_modules=["q_proj", "v_proj"],
# # # #     lora_dropout=0.05,
# # # #     bias="none",
# # # #     task_type="CAUSAL_LM"
# # # # )
# # # # model = get_peft_model(model, lora_config)

# # # # # === Tokenization function ===
# # # # def tokenize(batch):
# # # #     """
# # # #     Tokenizes instruction, input, and output fields together
# # # #     """
# # # #     texts = [
# # # #         f"Instruction: {inst}\nInput: {inp}\nAnswer: {out}"
# # # #         for inst, inp, out in zip(batch["instruction"], batch["input"], batch["output"])
# # # #     ]

# # # #     tokens = tokenizer(
# # # #         texts,
# # # #         truncation=True,
# # # #         max_length=512,
# # # #         padding="max_length",
# # # #     )

# # # #     tokens["labels"] = tokens["input_ids"].copy()
# # # #     return tokens

# # # # # === Apply tokenization ===
# # # # tokenized_dataset = dataset["train"].map(
# # # #     tokenize,
# # # #     batched=True,
# # # #     remove_columns=dataset["train"].column_names
# # # # )

# # # # # === Training arguments ===
# # # # training_args = TrainingArguments(
# # # #     output_dir=output_dir,
# # # #     per_device_train_batch_size=2,
# # # #     gradient_accumulation_steps=4,
# # # #     learning_rate=2e-4,
# # # #     num_train_epochs=2,
# # # #     save_steps=500,
# # # #     logging_steps=100,
# # # #     fp16=True,
# # # #     optim="paged_adamw_8bit",
# # # #     report_to="none",
# # # #     save_total_limit=2,
# # # # )

# # # # # === Trainer ===
# # # # trainer = Trainer(
# # # #     model=model,
# # # #     args=training_args,
# # # #     train_dataset=tokenized_dataset,
# # # #     tokenizer=tokenizer
# # # # )

# # # # # === Train ===
# # # # trainer.train()

# # # # # === Save adapter ===
# # # # adapter_dir = os.path.join(output_dir, "adapter")
# # # # os.makedirs(adapter_dir, exist_ok=True)
# # # # model.save_pretrained(adapter_dir)

# # # # print(f"✅ LoRA fine-tuning complete. Adapter saved at: {adapter_dir}")



# # # from datasets import load_dataset
# # # from transformers import (
# # #     AutoTokenizer,
# # #     AutoModelForCausalLM,
# # #     TrainingArguments,
# # #     Trainer,
# # #     BitsAndBytesConfig
# # # )
# # # from peft import LoraConfig, get_peft_model
# # # import torch
# # # import os

# # # # === Paths ===
# # # dataset_path = "data/lora_train.json"
# # # model_name = "meta-llama/Llama-3.2-3B"
# # # output_dir = "models/lora_llama3.2_ml"

# # # # === Load dataset ===
# # # dataset = load_dataset("json", data_files=dataset_path)

# # # # === Tokenizer ===
# # # tokenizer = AutoTokenizer.from_pretrained(model_name)
# # # tokenizer.pad_token = tokenizer.eos_token
# # # tokenizer.padding_side = "right"

# # # # === Quantization config (memory-efficient 4-bit) ===
# # # bnb_config = BitsAndBytesConfig(
# # #     load_in_4bit=True,
# # #     bnb_4bit_use_double_quant=True,
# # #     bnb_4bit_quant_type="nf4",
# # #     bnb_4bit_compute_dtype=torch.float16,
# # # )

# # # # === Model ===
# # # model = AutoModelForCausalLM.from_pretrained(
# # #     model_name,
# # #     quantization_config=bnb_config,
# # #     device_map="auto",
# # #     dtype=torch.float16,
# # # )

# # # # Enable gradient checkpointing safely
# # # model.gradient_checkpointing_enable()
# # # model.enable_input_require_grads()

# # # # === LoRA configuration ===
# # # lora_config = LoraConfig(
# # #     r=8,
# # #     lora_alpha=32,
# # #     target_modules=["q_proj", "v_proj"],
# # #     lora_dropout=0.05,
# # #     bias="none",
# # #     task_type="CAUSAL_LM"
# # # )
# # # model = get_peft_model(model, lora_config)

# # # # Ensure only LoRA parameters require gradients
# # # for name, param in model.named_parameters():
# # #     if "lora_" in name:
# # #         param.requires_grad = True
# # #     else:
# # #         param.requires_grad = False

# # # # === Tokenization function ===
# # # def tokenize(batch):
# # #     texts = [
# # #         f"Instruction: {inst}\nInput: {inp}\nAnswer: {out}"
# # #         for inst, inp, out in zip(batch["instruction"], batch["input"], batch["output"])
# # #     ]
# # #     tokens = tokenizer(
# # #         texts,
# # #         truncation=True,
# # #         max_length=512,
# # #         padding="max_length",
# # #     )
# # #     tokens["labels"] = tokens["input_ids"]
# # #     return tokens

# # # # Apply tokenization
# # # tokenized_dataset = dataset["train"].map(
# # #     tokenize,
# # #     batched=True,
# # #     remove_columns=dataset["train"].column_names
# # # )

# # # # === Training arguments (optimized for small GPU) ===
# # # training_args = TrainingArguments(
# # #     output_dir=output_dir,
# # #     per_device_train_batch_size=1,
# # #     gradient_accumulation_steps=8,  # effective batch size = 8
# # #     learning_rate=2e-4,
# # #     num_train_epochs=2,
# # #     save_steps=500,
# # #     logging_steps=50,
# # #     fp16=True,
# # #     optim="paged_adamw_8bit",
# # #     report_to="none",
# # #     save_total_limit=2,
# # # )

# # # # === Trainer ===
# # # trainer = Trainer(
# # #     model=model,
# # #     args=training_args,
# # #     train_dataset=tokenized_dataset,
# # #     tokenizer=tokenizer,
# # # )

# # # # === Train ===
# # # trainer.train()

# # # # === Save LoRA adapter ===
# # # adapter_dir = os.path.join(output_dir, "adapter")
# # # os.makedirs(adapter_dir, exist_ok=True)
# # # model.save_pretrained(adapter_dir)

# # # print(f"✅ LoRA fine-tuning complete. Adapter saved at: {adapter_dir}")



# import torch
# from datasets import load_dataset
# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     TrainingArguments,
#     Trainer,
#     BitsAndBytesConfig,
# )
# from peft import LoraConfig, get_peft_model

# # -------------------
# # Paths and parameters
# # -------------------
# dataset_path = "data/lora_train.json"
# model_name = "meta-llama/Llama-3.2-3B"
# output_dir = "models/lora_llama3.2_ml_optimized"

# # -------------------
# # Load dataset
# # -------------------
# dataset = load_dataset("json", data_files=dataset_path)

# # -------------------
# # Quantization config (for 4GB GPU)
# # -------------------
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
# )

# # -------------------
# # Load tokenizer and model
# # -------------------
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})

# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     quantization_config=bnb_config,
#     device_map="auto"
# )

# # -------------------
# # Enable gradient checkpointing for lower VRAM
# # -------------------
# model.gradient_checkpointing_enable()

# # -------------------
# # LoRA configuration
# # -------------------
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=16,
#     target_modules=["q_proj", "v_proj"],
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
# )
# model = get_peft_model(model, lora_config)

# # -------------------
# # Tokenization
# # -------------------
# def tokenize(batch):
#     texts = [
#         f"Instruction: {ex['instruction']}\nInput: {ex['input']}\nAnswer: {ex['output']}"
#         for ex in batch["data"]
#     ] if "data" in batch else [
#         f"Instruction: {ex['instruction']}\nInput: {ex['input']}\nAnswer: {ex['output']}"
#         for ex in batch
#     ]

#     tokens = tokenizer(
#         texts,
#         truncation=True,
#         max_length=512,
#         padding="max_length"
#     )
#     tokens["labels"] = tokens["input_ids"].copy()
#     return tokens

# # Check dataset structure
# first_key = list(dataset.keys())[0]
# tokenized_dataset = dataset[first_key].map(tokenize, batched=True)

# # -------------------
# # Training arguments
# # -------------------
# training_args = TrainingArguments(
#     output_dir=output_dir,
#     per_device_train_batch_size=1,            # lower batch size
#     gradient_accumulation_steps=8,            # simulate batch size of 8
#     learning_rate=1e-4,
#     num_train_epochs=2,
#     fp16=not torch.cuda.is_bf16_supported(),  # use fp16 if bf16 not supported
#     bf16=torch.cuda.is_bf16_supported(),
#     save_strategy="epoch",
#     logging_steps=50,
#     optim="paged_adamw_8bit",
#     report_to="none",
#     gradient_checkpointing=True,
#     max_grad_norm=1.0,
# )

# # -------------------
# # Trainer
# # -------------------
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_dataset,
#     tokenizer=tokenizer,
# )

# # -------------------
# # Train model
# # -------------------
# trainer.train()

# # -------------------
# # Save LoRA adapter
# # -------------------
# model.save_pretrained(f"{output_dir}/adapter")
# print("✅ LoRA fine-tuning complete. Adapter saved successfully!")


# # import os
# # import torch
# # from datasets import load_dataset
# # from transformers import (
# #     AutoTokenizer,
# #     AutoModelForCausalLM,
# #     TrainingArguments,
# #     Trainer,
# #     DataCollatorForLanguageModeling,
# # )
# # from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# # from transformers import BitsAndBytesConfig

# # # ============================================================
# # # CONFIGURATION
# # # ============================================================

# # BASE_MODEL = "mistralai/Mistral-7B-v0.1"  # or your chosen base model
# # DATA_PATH = "data.json"                   # path to your JSON dataset
# # OUTPUT_DIR = "outputs/lora-finetuned"
# # USE_4BIT = True                           # reduces GPU memory usage
# # MAX_LENGTH = 512                          # truncate tokens to this length
# # BATCH_SIZE = 1                            # small for 4GB GPU
# # EPOCHS = 2
# # LR = 2e-4

# # # ============================================================
# # # LOAD TOKENIZER & MODEL
# # # ============================================================

# # print("🔹 Loading tokenizer and model...")
# # tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
# # if tokenizer.pad_token is None:
# #     tokenizer.pad_token = tokenizer.eos_token

# # bnb_config = BitsAndBytesConfig(
# #     load_in_4bit=USE_4BIT,
# #     bnb_4bit_use_double_quant=True,
# #     bnb_4bit_quant_type="nf4",
# #     bnb_4bit_compute_dtype=torch.bfloat16
# # )

# # model = AutoModelForCausalLM.from_pretrained(
# #     BASE_MODEL,
# #     quantization_config=bnb_config if USE_4BIT else None,
# #     device_map="auto"
# # )

# # model.gradient_checkpointing_enable()
# # model = prepare_model_for_kbit_training(model)

# # # ============================================================
# # # APPLY LORA
# # # ============================================================

# # print("🔹 Applying LoRA configuration...")
# # lora_config = LoraConfig(
# #     r=8,
# #     lora_alpha=16,
# #     target_modules=["q_proj", "v_proj"],  # works well for Mistral/LLama models
# #     lora_dropout=0.05,
# #     bias="none",
# #     task_type="CAUSAL_LM"
# # )
# # model = get_peft_model(model, lora_config)

# # # ============================================================
# # # LOAD DATASET
# # # ============================================================

# # print("🔹 Loading dataset...")
# # dataset = load_dataset("json", data_files={"train": DATA_PATH})
# # first_key = "train"

# # print(f"Dataset size: {len(dataset[first_key])} samples")

# # # ============================================================
# # # TOKENIZATION FUNCTION
# # # ============================================================

# # def tokenize(batch):
# #     """
# #     Tokenize each example into model input format.
# #     """
# #     examples = batch

# #     # Handle wrapped dict structure
# #     if "data" in batch:
# #         examples = batch["data"]

# #     # Handle stringified JSON
# #     if isinstance(examples[0], str):
# #         import json
# #         examples = [json.loads(e) for e in examples]

# #     texts = [
# #         f"Instruction: {ex['instruction']}\nInput: {ex['input']}\nAnswer: {ex['output']}"
# #         for ex in examples
# #     ]

# #     return tokenizer(
# #         texts,
# #         truncation=True,
# #         padding="max_length",
# #         max_length=MAX_LENGTH
# #     )

# # # ============================================================
# # # TOKENIZE DATASET
# # # ============================================================

# # print("🔹 Tokenizing dataset...")
# # tokenized_dataset = dataset[first_key].map(tokenize, batched=True, remove_columns=dataset[first_key].column_names)

# # # ============================================================
# # # TRAINING SETUP
# # # ============================================================

# # data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# # training_args = TrainingArguments(
# #     output_dir=OUTPUT_DIR,
# #     per_device_train_batch_size=BATCH_SIZE,
# #     num_train_epochs=EPOCHS,
# #     learning_rate=LR,
# #     fp16=True,
# #     logging_steps=10,
# #     save_total_limit=2,
# #     save_strategy="epoch",
# #     report_to="none",
# #     optim="paged_adamw_32bit",
# # )

# # # ============================================================
# # # TRAINING
# # # ============================================================

# # print("🚀 Starting training...")
# # trainer = Trainer(
# #     model=model,
# #     args=training_args,
# #     train_dataset=tokenized_dataset,
# #     data_collator=data_collator,
# #     tokenizer=tokenizer,
# # )

# # trainer.train()

# # # ============================================================
# # # SAVE MODEL
# # # ============================================================

# # print("💾 Saving model...")
# # trainer.save_model(OUTPUT_DIR)
# # tokenizer.save_pretrained(OUTPUT_DIR)

# # print("✅ Fine-tuning complete! Model saved to:", OUTPUT_DIR)




# import os
# import torch
# from datasets import load_dataset
# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     TrainingArguments,
#     Trainer,
#     BitsAndBytesConfig,
# )
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# # ---------------------------
# # CONFIG
# # ---------------------------
# MODEL_NAME = "meta-llama/Llama-3.2-3B"   # ensure you have access on HF
# DATASET_PATH = os.path.join("data", "lora_train.json")  # your dataset
# OUTPUT_DIR = os.path.join("models", "lora_llama3.2_ml_optimized")
# MAX_LENGTH = 512
# PER_DEVICE_BATCH = 1          # keep 1 for 4GB GPU
# GRAD_ACCUM_STEPS = 8          # simulate bigger batch
# EPOCHS = 2
# LR = 2e-4
# SAMPLE_LIMIT = None           # set int to limit samples, or None to use all

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ---------------------------
# # Load dataset
# # ---------------------------
# print("🔹 Loading dataset from:", DATASET_PATH)
# dataset = load_dataset("json", data_files={"train": DATASET_PATH})
# print("Dataset splits:", list(dataset.keys()))
# print("Train size:", len(dataset["train"]))

# if SAMPLE_LIMIT:
#     dataset["train"] = dataset["train"].select(range(min(SAMPLE_LIMIT, len(dataset["train"]))))

# # ---------------------------
# # Quantization config
# # ---------------------------
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16,
# )

# # ---------------------------
# # Tokenizer & model load
# # ---------------------------
# print("🔹 Loading tokenizer and base model:", MODEL_NAME)
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

# # Ensure pad token exists
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
# tokenizer.padding_side = "right"

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     quantization_config=bnb_config,
#     device_map="auto",
#     torch_dtype=torch.float16
# )

# # Resize embeddings if tokenizer changed
# model.resize_token_embeddings(len(tokenizer))

# # Optimize for k-bit training and reduce memory
# model.gradient_checkpointing_enable()
# model = prepare_model_for_kbit_training(model)

# # ---------------------------
# # Apply LoRA
# # ---------------------------
# print("🔹 Applying LoRA adapter")
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=16,
#     target_modules=["q_proj", "v_proj"],
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM"
# )
# model = get_peft_model(model, lora_config)
# print("Trainable params (LoRA):")
# model.print_trainable_parameters()

# # ---------------------------
# # Tokenization function (robust)
# # ---------------------------
# def tokenize(batch):
#     """
#     Accepts a batch dict with keys 'instruction', 'input', 'output'.
#     Handles cases where HuggingFace passes strings or wrapped dicts.
#     Returns tokenized dict of lists (padding=max_length).
#     """
#     # HuggingFace mapped batches are dicts of lists. Get lists:
#     # batch["instruction"], batch["input"], batch["output"]
#     instructions = batch.get("instruction", None)
#     inputs = batch.get("input", None)
#     outputs = batch.get("output", None)

#     # If the dataset was loaded as list of full dict strings, try to parse
#     if instructions is None and isinstance(batch, list):
#         # batch is a list of dicts
#         instructions = [ex["instruction"] for ex in batch]
#         inputs = [ex.get("input", "") for ex in batch]
#         outputs = [ex.get("output", "") for ex in batch]

#     # Fallback: if still None, try to extract first element structure
#     if instructions is None:
#         # handle possible wrapped forms
#         examples = batch.get("data", None)
#         if examples:
#             instructions = [ex["instruction"] for ex in examples]
#             inputs = [ex.get("input", "") for ex in examples]
#             outputs = [ex.get("output", "") for ex in examples]
#         else:
#             raise ValueError("Unexpected batch format in tokenize(): " + str(batch.keys()))

#     texts = []
#     for inst, inp, out in zip(instructions, inputs, outputs):
#         inp = inp if inp is not None else ""
#         out = out if out is not None else ""
#         texts.append(f"Instruction: {inst}\nInput: {inp}\nAnswer: {out}")

#     tokenized = tokenizer(
#         texts,
#         truncation=True,
#         max_length=MAX_LENGTH,
#         padding="max_length",
#     )

#     # convert to lists if returned as tensors
#     tokenized["labels"] = tokenized["input_ids"].copy()
#     return tokenized

# # ---------------------------
# # Tokenize dataset
# # ---------------------------
# print("🔹 Tokenizing dataset (this may take a bit)...")
# tokenized = dataset["train"].map(tokenize, batched=True, remove_columns=dataset["train"].column_names)

# # ---------------------------
# # Training arguments
# # ---------------------------
# training_args = TrainingArguments(
#     output_dir=OUTPUT_DIR,
#     per_device_train_batch_size=PER_DEVICE_BATCH,
#     gradient_accumulation_steps=GRAD_ACCUM_STEPS,
#     num_train_epochs=EPOCHS,
#     learning_rate=LR,
#     fp16=True,
#     logging_steps=50,
#     save_strategy="epoch",
#     optim="paged_adamw_8bit",
#     report_to="none",
#     save_total_limit=2,
#     remove_unused_columns=False,
# )

# # ---------------------------
# # Trainer + train
# # ---------------------------
# print("🔹 Starting Trainer")
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized,
#     tokenizer=tokenizer,
# )

# trainer.train()

# # ---------------------------
# # Save adapter
# # ---------------------------
# adapter_dir = os.path.join(OUTPUT_DIR, "adapter")
# os.makedirs(adapter_dir, exist_ok=True)
# model.save_pretrained(adapter_dir)
# tokenizer.save_pretrained(adapter_dir)
# print("✅ LoRA fine-tuning complete. Adapter saved at:", adapter_dir)




# import os
# import torch
# from datasets import load_dataset
# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     TrainingArguments,
#     Trainer,
#     BitsAndBytesConfig,
# )
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# from tqdm import tqdm

# # ---------------------------
# # CONFIG
# # ---------------------------
# MODEL_NAME = "meta-llama/Llama-3.2-3B"
# DATASET_PATH = os.path.join("data", "lora_train.json")
# OUTPUT_DIR = os.path.join("models", "lora_llama3.2_optimized")
# MAX_LENGTH = 512
# PER_DEVICE_BATCH = 1
# GRAD_ACCUM_STEPS = 8
# EPOCHS = 2
# LR = 2e-4
# SAMPLE_LIMIT = None

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ---------------------------
# # Load dataset
# # ---------------------------
# print("🔹 Loading dataset...")
# dataset = load_dataset("json", data_files={"train": DATASET_PATH})
# print("Train size:", len(dataset["train"]))

# if SAMPLE_LIMIT:
#     dataset["train"] = dataset["train"].select(range(min(SAMPLE_LIMIT, len(dataset["train"]))))

# # ---------------------------
# # Quantization config
# # ---------------------------
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16,
# )

# # ---------------------------
# # Tokenizer & model
# # ---------------------------
# print("🔹 Loading tokenizer and model...")
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
# tokenizer.padding_side = "right"

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     quantization_config=bnb_config,
#     device_map="auto",
#     torch_dtype=torch.float16,
# )

# model.resize_token_embeddings(len(tokenizer))
# model = prepare_model_for_kbit_training(model)

# # ---------------------------
# # Apply LoRA
# # ---------------------------
# print("🔹 Applying LoRA adapter...")
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=16,
#     target_modules=["q_proj", "v_proj"],
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM"
# )
# model = get_peft_model(model, lora_config)
# print("Trainable parameters:")
# model.print_trainable_parameters()

# # ---------------------------
# # Tokenization function
# # ---------------------------
# def tokenize(batch):
#     instructions = batch.get("instruction", [])
#     inputs = batch.get("input", [])
#     outputs = batch.get("output", [])

#     texts = [
#         f"Instruction: {inst}\nInput: {inp if inp else ''}\nAnswer: {out if out else ''}"
#         for inst, inp, out in zip(instructions, inputs, outputs)
#     ]

#     tokenized = tokenizer(
#         texts,
#         truncation=True,
#         max_length=MAX_LENGTH,
#         padding="max_length",
#     )
#     tokenized["labels"] = tokenized["input_ids"].copy()
#     return tokenized

# # ---------------------------
# # Tokenize dataset
# # ---------------------------
# print("🔹 Tokenizing dataset...")
# tokenized_dataset = dataset["train"].map(
#     tokenize, batched=True, remove_columns=dataset["train"].column_names
# )

# # ---------------------------
# # Training arguments
# # ---------------------------
# training_args = TrainingArguments(
#     output_dir=OUTPUT_DIR,
#     per_device_train_batch_size=PER_DEVICE_BATCH,
#     gradient_accumulation_steps=GRAD_ACCUM_STEPS,
#     num_train_epochs=EPOCHS,
#     learning_rate=LR,
#     fp16=True,
#     logging_steps=10,
#     save_strategy="epoch",
#     optim="paged_adamw_8bit",
#     report_to="none",
#     save_total_limit=2,
#     remove_unused_columns=False,
# )

# # ---------------------------
# # Trainer
# # ---------------------------
# print("🔹 Starting Trainer...")

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_dataset,
#     tokenizer=tokenizer,
# )

# # ---------------------------
# # Optional: Test single forward pass
# # ---------------------------
# print("🔹 Testing single batch forward pass to ensure stability...")
# test_batch = {k: torch.tensor(v[:1]).to(model.device) for k, v in tokenized_dataset[:1].items() if k in ["input_ids", "attention_mask", "labels"]}
# with torch.cuda.amp.autocast():
#     outputs = model(**test_batch)
# print("Forward pass successful. Loss:", outputs.loss.item())

# # ---------------------------
# # Train with tqdm progress bar
# # ---------------------------
# print("🔹 Training started:")
# for epoch in range(EPOCHS):
#     print(f"\n=== Epoch {epoch+1}/{EPOCHS} ===")
#     for i in tqdm(range(0, len(tokenized_dataset), PER_DEVICE_BATCH), desc="Batches"):
#         batch = tokenized_dataset[i:i+PER_DEVICE_BATCH]
#         trainer.train_dataset = batch
#         trainer.train_step(batch)

# # ---------------------------
# # Save LoRA adapter
# # ---------------------------
# adapter_dir = os.path.join(OUTPUT_DIR, "adapter")
# os.makedirs(adapter_dir, exist_ok=True)
# model.save_pretrained(adapter_dir)
# tokenizer.save_pretrained(adapter_dir)
# print("✅ LoRA fine-tuning complete. Adapter saved at:", adapter_dir)






import os
import time
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ---------------------------
# CONFIG
# ---------------------------
MODEL_NAME = "meta-llama/Llama-3.2-3B"
DATASET_PATH = os.path.join("data", "lora_train.json")
OUTPUT_DIR = os.path.join("models", "lora_llama3.2_optimized")
MAX_LENGTH = 512
PER_DEVICE_BATCH = 1
GRAD_ACCUM_STEPS = 8
EPOCHS = 2
LR = 2e-4
SAMPLE_LIMIT = None

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# GPU check
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ---------------------------
# Load dataset
# ---------------------------
print("🔹 Loading dataset...")
dataset = load_dataset("json", data_files={"train": DATASET_PATH})
print("Train size:", len(dataset["train"]))

if SAMPLE_LIMIT:
    dataset["train"] = dataset["train"].select(range(min(SAMPLE_LIMIT, len(dataset["train"]))))

# ---------------------------
# Quantization config
# ---------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# ---------------------------
# Tokenizer & model
# ---------------------------
print("🔹 Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

model.resize_token_embeddings(len(tokenizer))
model = prepare_model_for_kbit_training(model)

# ---------------------------
# Apply LoRA
# ---------------------------
print("🔹 Applying LoRA adapter...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
print("Trainable parameters:")
model.print_trainable_parameters()

# ---------------------------
# Tokenization function
# ---------------------------
def tokenize(batch):
    instructions = batch.get("instruction", [])
    inputs = batch.get("input", [])
    outputs = batch.get("output", [])

    texts = [
        f"Instruction: {inst}\nInput: {inp if inp else ''}\nAnswer: {out if out else ''}"
        for inst, inp, out in zip(instructions, inputs, outputs)
    ]

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

# ---------------------------
# Tokenize dataset
# ---------------------------
print("🔹 Tokenizing dataset...")
tokenized_dataset = dataset["train"].map(
    tokenize, batched=True, remove_columns=dataset["train"].column_names
)

# ---------------------------
# Progress bar callback
# ---------------------------
class ProgressCallback(TrainerCallback):
    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        print(f"\nTraining for {self.total_steps} steps...\n")

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.start_time
        steps_done = state.global_step
        eta = elapsed / steps_done * (self.total_steps - steps_done) if steps_done > 0 else 0
        print(f"\rStep {steps_done}/{self.total_steps} | Elapsed: {int(elapsed)}s | ETA: {int(eta)}s", end="")

# ---------------------------
# Training arguments
# ---------------------------
total_steps = (len(tokenized_dataset) // PER_DEVICE_BATCH // GRAD_ACCUM_STEPS) * EPOCHS

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",
    report_to="none",
    save_total_limit=2,
    remove_unused_columns=False,
)

# ---------------------------
# Trainer
# ---------------------------
print("🔹 Starting Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    callbacks=[ProgressCallback(total_steps)]
)

# ---------------------------
# Optional: test forward pass
# ---------------------------
print("🔹 Testing single batch forward pass...")
test_batch = {k: torch.tensor(v[:1]).to(model.device) for k, v in tokenized_dataset[:1].items() if k in ["input_ids", "attention_mask", "labels"]}
with torch.amp.autocast(device_type=device):
    outputs = model(**test_batch)
print("Forward pass successful. Loss:", outputs.loss.item())

# ---------------------------
# Train
# ---------------------------
print("\n🔹 Training started...")
trainer.train()

# ---------------------------
# Save LoRA adapter
# ---------------------------
adapter_dir = os.path.join(OUTPUT_DIR, "adapter")
os.makedirs(adapter_dir, exist_ok=True)
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print("\n✅ LoRA fine-tuning complete. Adapter saved at:", adapter_dir)
