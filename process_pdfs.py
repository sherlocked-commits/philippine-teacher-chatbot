import fitz  # PyMuPDF
import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ──────────────────────────────────────────────
PDF_DIR = "pdfs"
OUTPUT_DIR = "data"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

PDF_FILES = {
    "magna_carta": "magna_carta.pdf",
    "ppst": "ppst.pdf"
}
# ────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path):
    """Extract raw text from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            full_text += f"\n[Page {page_num + 1}]\n{text}"
    doc.close()
    print(f"  Extracted {len(full_text)} characters")
    return full_text


def clean_text(text):
    """Basic text cleaning."""
    import re
    text = re.sub(r'\n{3,}', '\n\n', text)   # remove excessive blank lines
    text = re.sub(r'[ \t]+', ' ', text)       # collapse multiple spaces
    text = text.strip()
    return text


def chunk_text(text, source_name):
    """Split text into overlapping chunks using LangChain."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.create_documents(
        [text],
        metadatas=[{"source": source_name}]
    )
    print(f"  Created {len(chunks)} chunks")
    return chunks


def save_chunks(chunks, output_filename):
    """Save chunks to a JSON file for later use."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    data = [
        {
            "content": chunk.page_content,
            "source": chunk.metadata["source"]
        }
        for chunk in chunks
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  Saved to {output_path}")


def main():
    all_chunks = []

    for name, filename in PDF_FILES.items():
        pdf_path = os.path.join(PDF_DIR, filename)
        print(f"\nProcessing: {filename}")

        if not os.path.exists(pdf_path):
            print(f"  ⚠ File not found: {pdf_path}")
            continue

        # Step 1: Extract
        raw_text = extract_text_from_pdf(pdf_path)

        # Step 2: Clean
        clean = clean_text(raw_text)

        # Step 3: Save raw text (useful for debugging)
        raw_path = os.path.join(OUTPUT_DIR, f"{name}_raw.txt")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(clean)
        print(f"  Raw text saved to {raw_path}")

        # Step 4: Chunk
        chunks = chunk_text(clean, source_name=name)
        all_chunks.extend(chunks)

        # Step 5: Save per-document chunks
        save_chunks(chunks, f"{name}_chunks.json")

    # Save combined chunks
    save_chunks(all_chunks, "all_chunks.json")
    print(f"\n✅ Done! Total chunks: {len(all_chunks)}")
    print(f"   Combined file: data/all_chunks.json")


if __name__ == "__main__":
    main()