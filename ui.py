  # # import os
# # import base64
# # import torch
# # from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# # from peft import PeftModel
# # import gradio as gr

# # # -----------------------------
# # # CONFIG
# # # -----------------------------
# # BASE_MODEL = "meta-llama/Llama-3.2-3B"
# # ADAPTER_DIR = os.path.join(os.getcwd(), "models", "lora_llama3.2_optimized", "adapter")
# # BACKGROUND_IMAGE = os.path.join(os.getcwd(), "Selection.png")
# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # MAX_NEW_TOKENS = 256

# # # -----------------------------
# # # VERIFY FILES
# # # -----------------------------
# # print("🔹 Checking adapter path...")
# # if not os.path.isdir(ADAPTER_DIR):
# #     raise FileNotFoundError(f"❌ Adapter not found: {ADAPTER_DIR}")
# # for f in ["adapter_config.json", "adapter_model.safetensors"]:
# #     if not os.path.exists(os.path.join(ADAPTER_DIR, f)):
# #         raise FileNotFoundError(f"❌ Missing file: {f}")
# # print("✅ Adapter verified.")

# # # -----------------------------
# # # LOAD TOKENIZER + MODEL
# # # -----------------------------
# # tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
# # if tokenizer.pad_token is None:
# #     tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

# # bnb_config = BitsAndBytesConfig(
# #     load_in_4bit=True,
# #     bnb_4bit_use_double_quant=True,
# #     bnb_4bit_quant_type="nf4",
# #     bnb_4bit_compute_dtype=torch.float16,
# # )

# # print("🔹 Loading model...")
# # base_model = AutoModelForCausalLM.from_pretrained(
# #     BASE_MODEL,
# #     quantization_config=bnb_config,
# #     device_map="auto",
# # )
# # model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, device_map="auto")
# # model.eval()
# # print("✅ Model loaded successfully on", DEVICE)

# # # -----------------------------
# # # BACKGROUND IMAGE ENCODE
# # # -----------------------------
# # if not os.path.exists(BACKGROUND_IMAGE):
# #     raise FileNotFoundError("❌ Selection.png not found!")

# # with open(BACKGROUND_IMAGE, "rb") as f:
# #     bg_base64 = base64.b64encode(f.read()).decode("utf-8")

# # # -----------------------------
# # # CHAT FUNCTION
# # # -----------------------------
# # def generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS):
# #     inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024)
# #     inputs = {k: v.to(model.device) for k, v in inputs.items()}
# #     with torch.no_grad():
# #         outputs = model.generate(
# #             **inputs,
# #             max_new_tokens=max_new_tokens,
# #             temperature=0.7,
# #             top_p=0.9,
# #             do_sample=True,
# #             pad_token_id=tokenizer.eos_token_id,
# #         )
# #     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# # def chat_with_model(history, user_input):
# #     prompt = "".join([f"User: {u}\nAssistant: {a}\n" for u, a in history])
# #     prompt += f"User: {user_input}\nAssistant:"
# #     raw = generate_reply(prompt)
# #     reply = raw.split("Assistant:")[-1].strip() if "Assistant:" in raw else raw.strip()
# #     history.append((user_input, reply))
# #     return history, ""

# # # -----------------------------
# # # CSS
# # # -----------------------------
# # custom_css = f"""
# # .gradio-container {{
# #   background-image: url('data:image/png;base64,{bg_base64}') !important;
# #   background-size: cover !important;
# #   background-repeat: no-repeat !important;
# #   background-position: center !important;
# #   background-attachment: fixed !important;
# #   background-color: #0a0f19 !important;
# #   color: #00eaff !important;
# # }}
# # #chatbox {{
# #   border: 2px solid rgba(0,255,255,0.4);
# #   border-radius: 18px;
# #   backdrop-filter: blur(20px);
# #   box-shadow: 0 0 25px rgba(0,255,255,0.3);
# #   color: #e0ffff;
# # }}
# # textarea {{
# #   background: rgba(20,30,40,0.75) !important;
# #   border: 1px solid rgba(0,255,255,0.35) !important;
# #   color: #e0ffff !important;
# #   border-radius: 10px !important;
# # }}
# # button {{
# #   background: linear-gradient(90deg,#007bff,#00ffff);
# #   border: none;
# #   color: #fff !important;
# #   border-radius: 10px;
# #   font-weight: bold;
# #   box-shadow: 0 0 12px rgba(0,255,255,0.45);
# # }}
# # button:hover {{
# #   transform: scale(1.05);
# #   transition: all 0.2s ease;
# #   box-shadow: 0 0 18px rgba(0,255,255,0.65);
# # }}
# # #title {{
# #   text-align:center;
# #   color:#00ffff;
# #   font-size:32px;
# #   font-weight:700;
# #   text-shadow:0 0 15px #00ffff;
# #   margin-top:18px;
# # }}
# # #subtitle {{
# #   text-align:center;
# #   color:#b0e0e6;
# #   font-size:15px;
# #   margin-bottom:25px;
# # }}
# # footer {{visibility:hidden;}}
# # """

# # # -----------------------------
# # # FIX — Inject into Shadow Root for Gradio 5.x
# # # -----------------------------
# # background_js = f"""
# # () => {{
# #   function tryInject() {{
# #     const gradioApp = document.querySelector('body > gradio-app');
# #     if (gradioApp && gradioApp.shadowRoot) {{
# #       const rootDiv = gradioApp.shadowRoot.querySelector('#root');
# #       if (rootDiv) {{
# #         rootDiv.style.backgroundImage = "url('data:image/png;base64,{bg_base64}')";
# #         rootDiv.style.backgroundSize = "cover";
# #         rootDiv.style.backgroundRepeat = "no-repeat";
# #         rootDiv.style.backgroundPosition = "center";
# #         rootDiv.style.backgroundAttachment = "fixed";
# #         rootDiv.style.animation = "moveBg 25s linear infinite alternate";
# #         const style = document.createElement('style');
# #         style.innerHTML = `
# #           @keyframes moveBg {{
# #             0% {{ background-position: center top; filter: brightness(0.9); }}
# #             50% {{ background-position: center center; filter: brightness(1.05); }}
# #             100% {{ background-position: center bottom; filter: brightness(0.95); }}
# #           }}
# #         `;
# #         gradioApp.shadowRoot.appendChild(style);
# #       }} else {{
# #         setTimeout(tryInject, 200);
# #       }}
# #     }} else {{
# #       setTimeout(tryInject, 200);
# #     }}
# #   }}
# #   tryInject();
# # }}
# # """

# # # -----------------------------
# # # BUILD GRADIO APP
# # # -----------------------------
# # with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
# #     demo.load(None, None, None, js=background_js)

# #     gr.HTML("<div id='title'>🤖 Y.A.V.M.G.H.</div>")
# #     gr.HTML("<div id='subtitle'>Your Advanced Virtual Machine for Guided Help</div>")

# #     chatbot = gr.Chatbot(label="", elem_id="chatbox", height=500)
# #     with gr.Row():
# #         msg = gr.Textbox(
# #             placeholder="Type your question here...",
# #             label="Your Message",
# #             lines=2,
# #             scale=8
# #         )
# #         send = gr.Button("🚀 Send", scale=1)

# #     clear = gr.Button("🧹 Clear Chat")

# #     send.click(chat_with_model, [chatbot, msg], [chatbot, msg])
# #     msg.submit(chat_with_model, [chatbot, msg], [chatbot, msg])
# #     clear.click(lambda: None, None, chatbot, queue=False)

# # # -----------------------------
# # # LAUNCH
# # # -----------------------------
# # if __name__ == "__main__":
# #     print("✅ Launching Y.A.V.M.G.H. → http://127.0.0.1:7860")
# #     demo.launch(server_name="0.0.0.0", server_port=7860)


# # app_ui.py — Neon Glass Chat UI (with working Gradio 5.49.1 background)
# import os
# import base64
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# from peft import PeftModel
# import gradio as gr

# # -----------------------------
# # CONFIG
# # -----------------------------
# BASE_MODEL = "meta-llama/Llama-3.2-3B"
# ADAPTER_DIR = os.path.join(os.getcwd(), "models", "lora_llama3.2_optimized", "adapter")
# BACKGROUND_IMAGE = os.path.join(os.getcwd(), "Selection.png")
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# MAX_NEW_TOKENS = 256

# # -----------------------------
# # VERIFY FILES
# # -----------------------------
# print("🔹 Checking adapter path...")
# if not os.path.isdir(ADAPTER_DIR):
#     raise FileNotFoundError(f"❌ Adapter not found: {ADAPTER_DIR}")
# for f in ["adapter_config.json", "adapter_model.safetensors"]:
#     if not os.path.exists(os.path.join(ADAPTER_DIR, f)):
#         raise FileNotFoundError(f"❌ Missing file: {f}")
# print("✅ Adapter verified.")

# # -----------------------------
# # LOAD TOKENIZER + MODEL
# # -----------------------------
# tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16,
# )

# print("🔹 Loading model...")
# base_model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL,
#     quantization_config=bnb_config,
#     device_map="auto",
# )
# model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, device_map="auto")
# model.eval()
# print("✅ Model loaded successfully on", DEVICE)

# # -----------------------------
# # BACKGROUND ENCODE
# # -----------------------------
# if not os.path.exists(BACKGROUND_IMAGE):
#     raise FileNotFoundError("❌ Selection.png not found!")

# with open(BACKGROUND_IMAGE, "rb") as f:
#     bg_base64 = base64.b64encode(f.read()).decode("utf-8")

# # -----------------------------
# # CHAT FUNCTION
# # -----------------------------
# def generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS):
#     inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024)
#     inputs = {k: v.to(model.device) for k, v in inputs.items()}
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             temperature=0.7,
#             top_p=0.9,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#         )
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# def chat_with_model(history, user_input):
#     prompt = "".join([f"User: {u}\nAssistant: {a}\n" for u, a in history])
#     prompt += f"User: {user_input}\nAssistant:"
#     raw = generate_reply(prompt)
#     reply = raw.split("Assistant:")[-1].strip() if "Assistant:" in raw else raw.strip()
#     history.append((user_input, reply))
#     return history, ""

# # -----------------------------
# # GLASSY NEON CSS
# # -----------------------------
# custom_css = f"""
# .gradio-container {{
#   background-image: url('data:image/png;base64,{bg_base64}') !important;
#   background-size: cover !important;
#   background-repeat: no-repeat !important;
#   background-position: center !important;
#   background-attachment: fixed !important;
#   color: #00eaff !important;
#   overflow: hidden !important;
# }}

# #chatbox {{
#   background: rgba(10, 15, 25, 0.35) !important;
#   border: 1.5px solid rgba(0, 255, 255, 0.25) !important;
#   border-radius: 16px !important;
#   backdrop-filter: blur(20px) saturate(150%) !important;
#   box-shadow: 0 0 30px rgba(0,255,255,0.1), inset 0 0 15px rgba(0,255,255,0.1);
#   color: #e0ffff !important;
#   transition: all 0.3s ease-in-out;
# }}

# #chatbox:hover {{
#   box-shadow: 0 0 45px rgba(0,255,255,0.25), inset 0 0 20px rgba(0,255,255,0.15);
# }}

# textarea {{
#   background: rgba(15,25,35,0.55) !important;
#   border: 1px solid rgba(0,255,255,0.3) !important;
#   color: #d9ffff !important;
#   border-radius: 10px !important;
#   backdrop-filter: blur(15px);
# }}

# button {{
#   background: linear-gradient(90deg,#007bff,#00ffff);
#   border: none;
#   color: #fff !important;
#   border-radius: 10px;
#   font-weight: bold;
#   box-shadow: 0 0 14px rgba(0,255,255,0.4);
#   transition: 0.3s;
# }}

# button:hover {{
#   transform: scale(1.06);
#   box-shadow: 0 0 25px rgba(0,255,255,0.7);
# }}

# .chat-message, .message, .wrap, .bubble {{
#   background: rgba(20,35,45,0.4) !important;
#   border-radius: 12px;
#   border: 1px solid rgba(0,255,255,0.2);
#   backdrop-filter: blur(10px);
#   box-shadow: 0 0 10px rgba(0,255,255,0.15);
#   color: #e0faff;
#   padding: 8px 10px;
# }}

# #title {{
#   text-align:center;
#   color:#00ffff;
#   font-size:32px;
#   font-weight:700;
#   text-shadow:0 0 20px #00ffff;
#   margin-top:18px;
# }}
# #subtitle {{
#   text-align:center;
#   color:#b0e0e6;
#   font-size:15px;
#   margin-bottom:25px;
# }}
# footer {{visibility:hidden;}}
# """

# # -----------------------------
# # SHADOW ROOT INJECTION FIX
# # -----------------------------
# background_js = f"""
# () => {{
#   function tryInject() {{
#     const app = document.querySelector('body > gradio-app');
#     if (app && app.shadowRoot) {{
#       const rootDiv = app.shadowRoot.querySelector('#root');
#       if (rootDiv) {{
#         rootDiv.style.backgroundImage = "url('data:image/png;base64,{bg_base64}')";
#         rootDiv.style.backgroundSize = "cover";
#         rootDiv.style.backgroundRepeat = "no-repeat";
#         rootDiv.style.backgroundPosition = "center";
#         rootDiv.style.backgroundAttachment = "fixed";
#         rootDiv.style.animation = "moveBg 25s linear infinite alternate";
#         const style = document.createElement('style');
#         style.innerHTML = `
#           @keyframes moveBg {{
#             0% {{ background-position: center top; filter: brightness(0.9); }}
#             50% {{ background-position: center center; filter: brightness(1.05); }}
#             100% {{ background-position: center bottom; filter: brightness(0.95); }}
#           }}
#         `;
#         app.shadowRoot.appendChild(style);
#       }} else {{
#         setTimeout(tryInject, 200);
#       }}
#     }} else {{
#       setTimeout(tryInject, 200);
#     }}
#   }}
#   tryInject();
# }}
# """

# # -----------------------------
# # BUILD GRADIO APP
# # -----------------------------
# with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
#     demo.load(None, None, None, js=background_js)

#     gr.HTML("<div id='title'>🤖 Y.A.V.M.G.H.</div>")
#     gr.HTML("<div id='subtitle'>Your Advanced Virtual Machine for Guided Help</div>")

#     chatbot = gr.Chatbot(label="", elem_id="chatbox", height=500)
#     with gr.Row():
#         msg = gr.Textbox(
#             placeholder="Type your question here...",
#             label="Your Message",
#             lines=2,
#             scale=8
#         )
#         send = gr.Button("🚀 Send", scale=1)

#     clear = gr.Button("🧹 Clear Chat")

#     send.click(chat_with_model, [chatbot, msg], [chatbot, msg])
#     msg.submit(chat_with_model, [chatbot, msg], [chatbot, msg])
#     clear.click(lambda: None, None, chatbot, queue=False)

# # -----------------------------
# # LAUNCH
# # -----------------------------
# if __name__ == "__main__":
#     print("✅ Launching Y.A.V.M.G.H. → http://127.0.0.1:7860")
#     demo.launch(server_name="0.0.0.0", server_port=7860)


# ===============================================================
# Genie — Liquid Glass UI (Perfect Alignment + Floating Bubbles)
# Fully Compatible with Gradio 5.49.1
# ===============================================================

# import os
# import base64
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# from peft import PeftModel
# import gradio as gr

# # -----------------------------
# # CONFIG
# # -----------------------------
# BASE_MODEL = "meta-llama/Llama-3.2-3B"
# ADAPTER_DIR = os.path.join(os.getcwd(), "models", "lora_llama3.2_optimized", "adapter")
# BACKGROUND_IMAGE = os.path.join(os.getcwd(), "Selection.png")
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# MAX_NEW_TOKENS = 256

# # -----------------------------
# # VERIFY FILES
# # -----------------------------
# print("🔹 Checking adapter path...")
# if not os.path.isdir(ADAPTER_DIR):
#     raise FileNotFoundError(f"❌ Adapter not found: {ADAPTER_DIR}")
# for f in ["adapter_config.json", "adapter_model.safetensors"]:
#     if not os.path.exists(os.path.join(ADAPTER_DIR, f)):
#         raise FileNotFoundError(f"❌ Missing file: {f}")
# print("✅ Adapter verified.")

# # -----------------------------
# # LOAD TOKENIZER + MODEL
# # -----------------------------
# tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16,
# )

# print("🔹 Loading model...")
# base_model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL,
#     quantization_config=bnb_config,
#     device_map="auto",
# )
# model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, device_map="auto")
# model.eval()
# print("✅ Model loaded successfully on", DEVICE)

# # -----------------------------
# # BACKGROUND ENCODE
# # -----------------------------
# if not os.path.exists(BACKGROUND_IMAGE):
#     raise FileNotFoundError("❌ Selection.png not found!")

# with open(BACKGROUND_IMAGE, "rb") as f:
#     bg_base64 = base64.b64encode(f.read()).decode("utf-8")

# # -----------------------------
# # CHAT FUNCTION
# # -----------------------------
# def generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS):
#     inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024)
#     inputs = {k: v.to(model.device) for k, v in inputs.items()}
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             temperature=0.7,
#             top_p=0.9,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#         )
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# def chat_with_model(history, user_input):
#     prompt = "".join([f"User: {u}\nAssistant: {a}\n" for u, a in history])
#     prompt += f"User: {user_input}\nAssistant:"
#     raw = generate_reply(prompt)
#     reply = raw.split("Assistant:")[-1].strip() if "Assistant:" in raw else raw.strip()
#     history.append((user_input, reply))
#     return history, ""

# # -----------------------------
# # LIQUID GLASS CHAT REGION CSS
# # -----------------------------
# custom_css = f"""
# /* Background */
# .gradio-container {{
#   background-image: url('data:image/png;base64,{bg_base64}');
#   background-size: cover !important;
#   background-position: center !important;
#   background-attachment: fixed !important;
#   overflow: hidden !important;
#   font-family: 'Poppins', sans-serif !important;
# }}

# /* Chat Region = Liquid Glass */
# #chatbox {{
#   background: rgba(255,255,255,0.07) !important;
#   border-radius: 20px !important;
#   backdrop-filter: blur(40px) saturate(170%);
#   -webkit-backdrop-filter: blur(40px) saturate(170%);
#   border: 1px solid rgba(255,255,255,0.18);
#   padding: 15px;
#   box-shadow: 0 0 40px rgba(0,255,255,0.20), inset 0 0 20px rgba(255,255,255,0.10);
# }}

# /* Floating Chat Bubbles */
# .gr-chatbot .message {{
#   border-radius: 18px !important;
#   padding: 12px 16px !important;
#   background: rgba(255,255,255,0.12) !important;
#   backdrop-filter: blur(25px) saturate(180%);
#   border: 1px solid rgba(255,255,255,0.25);
#   box-shadow: 0 8px 25px rgba(0,0,0,0.25);
#   color: #e8ffff !important;
# }}

# .gr-chatbot .user-message {{
#   background: rgba(0,255,255,0.18) !important;
#   border: 1px solid rgba(0,255,255,0.4);
# }}

# .gr-chatbot .assistant-message {{
#   background: rgba(255,255,255,0.10) !important;
#   border: 1px solid rgba(255,255,255,0.35);
# }}

# /* Textbox = Glass */
# textarea {{
#   background: rgba(255,255,255,0.09) !important;
#   backdrop-filter: blur(20px);
#   border-radius: 12px !important;
#   border: 1px solid rgba(255,255,255,0.25) !important;
#   color: #e0ffff !important;
# }}

# button {{
#   background: rgba(0,255,255,0.25) !important;
#   border: 1px solid rgba(0,255,255,0.5) !important;
#   border-radius: 12px !important;
#   color: white !important;
#   font-weight: 600;
# }}
# button:hover {{
#   transform: scale(1.05);
#   background: rgba(0,255,255,0.45) !important;
# }}
# """
# background_js = f"""
# () => {{
#   function inject() {{
#     const app = document.querySelector('body > gradio-app');
#     if (app && app.shadowRoot) {{
#       app.shadowRoot.querySelector('#root').style.backgroundImage =
#         "url('data:image/png;base64,{bg_base64}')";
#     }} else {{
#       setTimeout(inject, 200);
#     }}
#   }}
#   inject();
# }}
# """

# # -----------------------------
# # BUILD UI
# # -----------------------------
# with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
#     demo.load(None, None, None, js=background_js)

#     gr.HTML("<h1 style='text-align:center;color:#00ffff;text-shadow:0 0 20px #00ffff;'>🤖 Y.A.V.M.G.H.</h1>")
#     gr.HTML("<p style='text-align:center;color:#b0e0e6;'>Your Advanced Virtual Machine for Guided Help</p>")

#     chatbot = gr.Chatbot(label="", elem_id="chatbox", height=520, bubble_full_width=False)

#     with gr.Row():
#         msg = gr.Textbox(
#             placeholder="Type your query here...",
#             label="Hii...How can I help you",
#             lines=2,
#             scale=8
#         )
#         send = gr.Button("🚀 Send", scale=1)

#     clear = gr.Button("🧹 Clear Chat")

#     send.click(chat_with_model, [chatbot, msg], [chatbot, msg])
#     msg.submit(chat_with_model, [chatbot, msg], [chatbot, msg])
#     clear.click(lambda: None, None, chatbot)

# # -----------------------------
# # LAUNCH
# # -----------------------------
# if __name__ == "__main__":
#     print("🚀 Launching Genie at http://127.0.0.1:7860")
#     demo.launch(server_name="0.0.0.0", server_port=7860)

# app_ui.py
import os
import base64
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import gradio as gr

# -----------------------------
# CONFIG
# -----------------------------
BASE_MODEL = "meta-llama/Llama-3.2-3B"
ADAPTER_DIR = os.path.join(os.getcwd(), "models", "lora_llama3.2_optimized", "adapter")
BACKGROUND_IMAGE = os.path.join(os.getcwd(), "Selection.png")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Make max_new_tokens larger so the model has space to output longer paragraphs
MAX_NEW_TOKENS = 512
# Safety limits
MAX_INPUT_LENGTH = 1500

# -----------------------------
# VERIFY FILES
# -----------------------------
print("🔹 Checking adapter path...")
if not os.path.isdir(ADAPTER_DIR):
    raise FileNotFoundError(f"❌ Adapter not found: {ADAPTER_DIR}")
for f in ["adapter_config.json", "adapter_model.safetensors"]:
    if not os.path.exists(os.path.join(ADAPTER_DIR, f)):
        raise FileNotFoundError(f"❌ Missing file: {f}")
print("✅ Adapter verified.")

# -----------------------------
# LOAD TOKENIZER + MODEL
# -----------------------------
print("🔹 Loading tokenizer...")
# Use adapter tokenizer if present, otherwise fallback to base model tokenizer
tok_source = ADAPTER_DIR if os.path.exists(os.path.join(ADAPTER_DIR, "tokenizer.json")) else BASE_MODEL
tokenizer = AutoTokenizer.from_pretrained(tok_source, use_fast=True)
# ensure pad token exists
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

# bitsandbytes quant config (same style you've used)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("🔹 Loading base model (quantized)...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

print("🔹 Applying LoRA adapter (Peft)...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR, device_map="auto")
# If we added tokens to tokenizer, resize embeddings so generation isn't truncated or misaligned.
model.resize_token_embeddings(len(tokenizer))
model.eval()
# Ensure model is on correct device
try:
    # Some PeftModel + device_map="auto" setups already placed model on device; this is safe
    model.to(DEVICE)
except Exception:
    pass

print("✅ Model loaded successfully on", DEVICE)

# -----------------------------
# BACKGROUND ENCODE
# -----------------------------
if not os.path.exists(BACKGROUND_IMAGE):
    raise FileNotFoundError("❌ Selection.png not found in project root")

with open(BACKGROUND_IMAGE, "rb") as f:
    bg_base64 = base64.b64encode(f.read()).decode("utf-8")

# -----------------------------
# HELPER: safe prompt builder (paragraph-mode answers)
# -----------------------------
def build_prompt(history, user_message):
    """
    Build the prompt in a simple conversational style so the model knows
    to produce paragraph-style answers. We use 'User:' and 'Assistant:' markers.
    """
    prompt = ""
    for u, a in history:
        # keep prior turns (if any)
        prompt += f"User: {u}\nAssistant: {a}\n"
    prompt += f"User: {user_message}\nAssistant:"
    return prompt

# -----------------------------
# GENERATION: fixed to avoid halting/truncation
# -----------------------------
def generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS):
    """
    Deterministic-ish but high-quality generation parameters that avoid
    premature stopping and produce full paragraph answers.
    """
    # Tokenize with truncation to model input capacity
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
        padding=True,
    )
    # Move to correct device
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generation arguments tuned to produce longer paragraphs and avoid early stopping.
    # - max_new_tokens increased
    # - top_p moderately high for diversity
    # - repetition_penalty to reduce repetitions
    # - do_sample True to keep richness (you can set False for deterministic greedy output)
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.95,
        do_sample=True,
        repetition_penalty=1.05,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        # use_cache=True often helps speed when supported
        use_cache=True,
    )

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # The model's generation will contain the whole conversation; return assistant part
    # split by last "Assistant:" to recover only the assistant reply
    if "Assistant:" in decoded:
        reply = decoded.split("Assistant:")[-1].strip()
    else:
        reply = decoded.strip()
    return reply

# -----------------------------
# CHAT CALLBACK
# -----------------------------
def chat_with_model(history, user_input):
    """
    history: list of tuples [(user, assistant), ...]
    user_input: new user query string
    Returns updated history and clears input box as required by Gradio
    """
    # ensure history is in expected format
    if history is None:
        history = []
    # Keep chat display history to build prompt
    prompt = build_prompt(history, user_input)
    # Generate (blocking) — this returns the full paragraph answer
    reply = generate_reply(prompt)
    # Append to history & return
    history.append((user_input, reply))
    return history, ""

# -----------------------------
# CSS (keeps your base UI look, no major layout changes)
# -----------------------------
# Note: using a normal string with __BG__ placeholder so braces in CSS don't conflict.
CSS_TEMPLATE = """
.gradio-container {
  background-image: url('data:image/png;base64,__BG__');
  background-size: cover !important;
  background-position: center !important;
  background-attachment: fixed !important;
  overflow: hidden !important;
  font-family: 'Poppins', sans-serif !important;
}

/* Chatbox glass */
#chatbox {
  background: rgba(255,255,255,0.03) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(18px) saturate(140%);
  -webkit-backdrop-filter: blur(18px) saturate(140%);
  border: 1px solid rgba(0,255,200,0.06);
  padding: 14px;
  box-shadow: 0 10px 40px rgba(0,0,0,0.6), inset 0 0 30px rgba(0,255,200,0.02);
  color: #e8fff8;
}

/* bubble-like messages inside the Gradio Chatbot */
.gr-chatbot .message {
  background: rgba(255,255,255,0.02) !important;
  border-radius: 12px !important;
  padding: 10px 12px !important;
  border: 1px solid rgba(255,255,255,0.03);
  box-shadow: 0 6px 18px rgba(0,0,0,0.45);
  color: #dfeff0 !important;
}

/* user / assistant subtle differences */
.gr-chatbot .user-message {
  background: rgba(0,160,255,0.06) !important;
  border: 1px solid rgba(0,160,255,0.06);
}
.gr-chatbot .assistant-message {
  background: rgba(255,255,255,0.02) !important;
  border: 1px solid rgba(255,255,255,0.03);
}

/* Textbox glass */
textarea {
  background: rgba(255,255,255,0.04) !important;
  backdrop-filter: blur(12px) !important;
  border-radius: 10px !important;
  border: 1px solid rgba(255,255,255,0.06) !important;
  color: #e0ffff !important;
}

/* Buttons */
button {
  background: linear-gradient(90deg,#007bff,#00ffff);
  border: none;
  color: #fff !important;
  border-radius: 10px;
  font-weight: bold;
  box-shadow: 0 0 12px rgba(0,255,255,0.4);
}
button:hover {
  transform: scale(1.03);
}

/* small helpers */
#title { text-align:center; color:#00fff0; text-shadow:0 0 14px #00fff0; }
footer { visibility: hidden; }
"""

CUSTOM_CSS = CSS_TEMPLATE.replace("__BG__", bg_base64)

# JS to inject background into gradio-app shadow root (works for Gradio 5.x)
BACKGROUND_JS = f"""
() => {{
  function tryInject() {{
    const app = document.querySelector('body > gradio-app');
    if (app && app.shadowRoot) {{
      const rootDiv = app.shadowRoot.querySelector('#root');
      if (rootDiv) {{
        rootDiv.style.backgroundImage = "url('data:image/png;base64,{bg_base64}')";
        rootDiv.style.backgroundSize = "cover";
        rootDiv.style.backgroundPosition = "center";
        rootDiv.style.backgroundAttachment = "fixed";
      }} else {{
        setTimeout(tryInject, 150);
      }}
    }} else {{
      setTimeout(tryInject, 150);
    }}
  }}
  tryInject();
}}
"""

# -----------------------------
# BUILD UI (kept as base layout you asked)
# -----------------------------
with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    demo.load(None, None, None, js=BACKGROUND_JS)

    gr.HTML("<h1 id='title'>🤖 Y.A.V.M.G.H.</h1>")
    gr.HTML("<p style='text-align:center;color:#bdfcff;'>Your Advanced Virtual Machine for Guided Help</p>")

    chatbot = gr.Chatbot(label="", elem_id="chatbox", height=520, bubble_full_width=False)

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Type your query here...",
            label="Hii...How can I help you",
            lines=2,
            scale=8
        )
        send = gr.Button("🚀 Send", scale=1)

    clear = gr.Button("🧹 Clear Chat")

    send.click(chat_with_model, [chatbot, msg], [chatbot, msg])
    msg.submit(chat_with_model, [chatbot, msg], [chatbot, msg])
    clear.click(lambda: None, None, chatbot)

# -----------------------------
# LAUNCH
# -----------------------------
if __name__ == "__main__":
    print("🚀 Launching Genie at http://127.0.0.1:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860)
