import os
import json
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def extract_text_from_pdfs(pdf_dir):
    text_data = []
    for file in os.listdir(pdf_dir):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(pdf_dir, file)
            reader = PdfReader(pdf_path)
            
            for page_num, page in enumerate(reader.pages, start=1):
                if page.extract_text():
                    text_data.append({
                        "book": file,
                        "page": page_num,
                        "text": page.extract_text()
                    })
            print(f"[INFO] Extracted {len(reader.pages)} pages from {file}")
    return text_data

def chunk_text(text_data, chunk_size=1000, overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    chunks = []
    for entry in text_data:
        split_chunks = splitter.split_text(entry["text"])
        for i, chunk in enumerate(split_chunks):
            chunks.append({
                "id": f"{entry['book']}_p{entry['page']}_chunk_{i}",
                "text": chunk,
                "metadata": {
                    "source": entry["book"],
                    "page": entry["page"],
                    "chunk_id": i
                }
            })
    return chunks

if __name__ == "__main__":
    # Make paths relative to the script file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_dir = os.path.join(script_dir, "..", "data", "books")
    out_file = os.path.join(script_dir, "..", "data", "chunks.jsonl")

    text_data = extract_text_from_pdfs(pdf_dir)
    chunks = chunk_text(text_data)

    with open(out_file, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"[INFO] Saved {len(chunks)} chunks to {out_file}")
