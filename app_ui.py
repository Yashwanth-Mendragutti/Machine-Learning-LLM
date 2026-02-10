# app_ui.py
import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel
import gradio as gr

# -----------------------------
# CONFIG
# -----------------------------
BASE_MODEL = "meta-llama/Llama-3.2-3B"
ADAPTER_DIR = os.path.join(os.getcwd(), "models", "lora_llama3.2_optimized", "adapter")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 256
BACKGROUND_IMAGE = os.path.join(os.getcwd(), "C:/Users/yashw/Videos/book-llm/Selection.png")

# -----------------------------
# VERIFY FILES
# -----------------------------
print("🔹 Checking adapter path...")
if not os.path.isdir(ADAPTER_DIR):
    raise FileNotFoundError(f"❌ Adapter not found: {ADAPTER_DIR}")

required = ["adapter_config.json", "adapter_model.safetensors"]
missing = [f for f in required if not os.path.exists(os.path.join(ADAPTER_DIR, f))]
if missing:
    raise FileNotFoundError(f"❌ Missing adapter files: {missing}")

print("✅ Adapter verified:", ADAPTER_DIR)

# -----------------------------
# LOAD TOKENIZER + MODEL
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, device_map="auto")
model.eval()
print("✅ Model loaded successfully on", DEVICE)

# -----------------------------
# CHAT LOGIC
# -----------------------------
def generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def chat_with_model(history, user_input):
    prompt = ""
    for u, a in history:
        prompt += f"User: {u}\nAssistant: {a}\n"
    prompt += f"User: {user_input}\nAssistant:"

    raw_output = generate_reply(prompt)
    reply = raw_output.split("Assistant:")[-1].strip() if "Assistant:" in raw_output else raw_output.strip()
    history.append((user_input, reply))
    return history, ""

# -----------------------------
# CUSTOM CSS (FULL NEON UI)
# -----------------------------
bg_path = BACKGROUND_IMAGE.replace("\\", "/")

custom_css = f"""
body {{
  background-image: url("file/{bg_path}");
  background-size: cover;
  background-repeat: no-repeat;
  background-position: center;
  background-attachment: fixed;
  font-family: 'Poppins', sans-serif;
}}

.gradio-container {{
  background: rgba(10, 15, 25, 0.6) !important;
  color: #00eaff !important;
}}

#chatbox {{
  border: 2px solid rgba(0, 255, 255, 0.5);
  border-radius: 18px;
  backdrop-filter: blur(20px);
  box-shadow: 0 0 30px rgba(0, 255, 255, 0.3);
  color: #e0ffff;
}}

.chat-message {{
  display: flex;
  align-items: flex-start;
  margin: 8px 0;
  padding: 10px 14px;
  border-radius: 14px;
  background: rgba(0, 255, 255, 0.07);
  border: 1px solid rgba(0, 255, 255, 0.15);
  animation: fadeIn 0.4s ease-in;
  line-height: 1.5;
}}

.user-message {{
  justify-content: flex-end;
  text-align: right;
  background: rgba(0, 150, 255, 0.15);
}}

.assistant-message {{
  justify-content: flex-start;
  text-align: left;
  background: rgba(0, 255, 200, 0.12);
}}

.chat-icon {{
  width: 32px;
  height: 32px;
  margin-right: 10px;
  filter: drop-shadow(0 0 6px #00FFFF);
}}

.user-icon {{
  filter: drop-shadow(0 0 6px #00AFFF);
}}

.assistant-icon {{
  filter: drop-shadow(0 0 6px #00FFFF);
}}

#title {{
  text-align: center;
  color: #00FFFF;
  font-size: 32px;
  font-weight: bold;
  text-shadow: 0 0 15px #00FFFF;
  margin-top: 20px;
}}

#subtitle {{
  text-align: center;
  color: #B0E0E6;
  font-size: 15px;
  margin-bottom: 25px;
}}

textarea {{
  background: rgba(20, 30, 40, 0.75) !important;
  border: 1px solid rgba(0, 255, 255, 0.4) !important;
  color: #e0ffff !important;
  border-radius: 10px !important;
}}

button {{
  background: linear-gradient(90deg, #007bff, #00ffff);
  border: none;
  color: #fff !important;
  border-radius: 10px;
  font-weight: bold;
  box-shadow: 0 0 12px rgba(0, 255, 255, 0.5);
}}

button:hover {{
  transform: scale(1.05);
  transition: all 0.2s ease;
  box-shadow: 0 0 18px rgba(0, 255, 255, 0.7);
}}

@keyframes fadeIn {{
  from {{ opacity: 0; transform: translateY(8px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}

footer {{visibility: hidden;}}
"""

# -----------------------------
# BUILD GRADIO UI
# -----------------------------
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.HTML("<div id='title'>🤖 Y.A.V.M.G.H. </div>")
    gr.HTML("<div id='subtitle'>Your Advanced Virtual Machine for Guided Help</div>")

    chatbot = gr.Chatbot(label="", elem_id="chatbox", height=500)
    
    with gr.Row():
        msg = gr.Textbox(
            placeholder="Type your question here...",
            label="Your Message",
            lines=2,
            scale=8
        )
        send = gr.Button("🚀 Send", scale=1)

    clear = gr.Button("🧹 Clear Chat")

    send.click(chat_with_model, [chatbot, msg], [chatbot, msg])
    msg.submit(chat_with_model, [chatbot, msg], [chatbot, msg])
    clear.click(lambda: None, None, chatbot, queue=False)

# -----------------------------
# LAUNCH
# -----------------------------
if __name__ == "__main__":
    print("✅ Launching Y.A.V.M.G.H. UI → http://127.0.0.1:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860)



app_ui.py — Y.A.V.M.G.H.
Neon Glass UI + Base64 background fix + LoRA adapter loading

