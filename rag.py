import faiss
import numpy as np
import requests
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import torch
PDF_FILE = "dv.pdf"
CHUNK_SIZE = 700
TOP_K = 3
MODEL_NAME = "phi3" 
device = "cuda" if torch.cuda.is_available() else "cpu"

print("CUDA Available:", torch.cuda.is_available())
print("Using Device:", device)
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=device
)
def load_pdf(pdf_path):
    try:
        reader = PdfReader(pdf_path)

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        return text

    except Exception as e:
        print("PDF Reading Error:", e)
        return ""
def create_chunks(text, chunk_size):

    chunks = []

    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    return chunks
def build_index(chunks):

    print(f"Total chunks created: {len(chunks)}")
    print("Generating embeddings...")

    embeddings = embedding_model.encode(
        chunks,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("Embeddings generated successfully!")

    return index
def retrieve(query, index, chunks, top_k):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])

    return results
def ask_llm(prompt):

    try:

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=600
        )

        response.raise_for_status()

        return response.json()["response"]

    except Exception as e:
        return f"Error: {e}"
def rag_answer(question, index, chunks):

    retrieved_docs = retrieve(
        question,
        index,
        chunks,
        TOP_K
    )

    context = "\n\n".join(retrieved_docs)

    prompt = f"""
You are an AI Study Assistant.

Context:
{context}

Question:
{question}

Instructions:
- Answer only using the given context.
- If context is insufficient, say so.
- If asked for MCQs, generate MCQs with answers.
- If asked for assessments, create assessments.
- Explain concepts clearly.
- Use student-friendly language.

Answer:
"""

    return ask_llm(prompt)
def main():

    print("Reading PDF...")

    text = load_pdf(PDF_FILE)

    if not text.strip():
        print("Error: No text extracted from PDF.")
        return

    print("Characters extracted:", len(text))

    print("Creating chunks...")

    chunks = create_chunks(
        text,
        CHUNK_SIZE
    )

    print("Chunks created:", len(chunks))

    if len(chunks) == 0:
        print("Error: No chunks created.")
        return

    try:
        index = build_index(chunks)

    except Exception as e:
        print("Embedding Error:", e)
        return

    print("\nRAG System Ready!")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        answer = rag_answer(
            question,
            index,
            chunks
        )

        print("\nAssistant:")
        print(answer)
        print()
if __name__ == "__main__":
    main()