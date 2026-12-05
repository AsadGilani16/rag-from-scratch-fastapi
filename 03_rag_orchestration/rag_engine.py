import chromadb
from pypdf import PdfReader
import os
from dotenv import load_dotenv
from groq import Groq
import io
<<<<<<< HEAD
from rank_bm25 import BM25Okapi
import json
import re
=======
>>>>>>> ee4b3754dc03a171c2fb3c3c644a2fe4739e6cb1

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "02_vector_database", "my_chroma_db")
)
<<<<<<< HEAD
BM25_STORE_PATH = os.path.join(os.path.dirname(DB_PATH), "bm25_chunks.json")
=======
>>>>>>> ee4b3754dc03a171c2fb3c3c644a2fe4739e6cb1

chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_or_create_collection(name="pdf_documents")

<<<<<<< HEAD
##small helpers

=======
>>>>>>> ee4b3754dc03a171c2fb3c3c644a2fe4739e6cb1

def extract_text(file_path: str) -> str:
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    else:
        raise ValueError("Unsupported file format")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks

<<<<<<< HEAD
def load_chunk_records()->list[dict]:
    if not os.path.exists(BM25_STORE_PATH):
        return []
    with open(BM25_STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_chunk_records(records: list[dict])-> None:
    os.makedirs(os.path.dirname(BM25_STORE_PATH), exist_ok=True)
    with open(BM25_STORE_PATH, "r", encoding= "utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

##normalisation
def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())

def build_bm25_index() -> tuple[BM25Okapi | None, list[dict]]:
    records = load_chunk_records()
    if not records:
        return None, []
    tokenized_corpus = [tokenize_for_bm25(rec["text"]) for rec in records]
    return BM25Okapi(tokenized_corpus), records

def extract_pdf_pages_from_reader(reader: PdfReader) -> list[tuple[int, str]]:
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text()
        if extracted and extracted.strip():
            pages.append((page_num, extracted))
    return pages

def store_chunks(file_name: str, chunk_entries: list[tuple[str, int | str]]) -> int:
    ids = [f"{file_name}_chunk_{i}" for i in range(len(chunk_entries))]
    documents = [text for text, _ in chunk_entries]
    metadatas = [
        {"source": file_name, "chunk_index": i, "page": page}
        for i, (_, page) in enumerate(chunk_entries)
    ]

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    record_map = {rec["id"]: rec for rec in load_chunk_records()}
    for chunk_id, doc, meta in zip(ids, documents, metadatas):
        record_map[chunk_id] = {
            "id": chunk_id,
            "text": doc,
            "metadata": meta,
        }

    save_chunk_records(list(record_map.values()))
    return len(chunk_entries)

def ingest_document(file_path: str):
    file_name = os.path.basename(file_path)

    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        pages = extract_pdf_pages_from_reader(reader)
        chunk_entries: list[tuple[str, int | str]] = []
        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=500, overlap=50):
                chunk_entries.append((piece, page_num))
    elif file_path.endswith(".txt"):
        raw_text = extract_text(file_path)
        chunk_entries = [
            (piece, "N/A") for piece in chunk_text(raw_text, chunk_size=500, overlap=50)
        ]
    else:
        raise ValueError("Unsupported file format")

    count = store_chunks(file_name=file_name, chunk_entries=chunk_entries)
    print(f"Successfully ingested {count} chunks from '{file_name}' into ChromaDB + BM25 store!")
    return count
=======
def ingest_document(file_path: str):
    print(f"Reading {file_path}...")
    raw_text = extract_text(file_path)
    chunks = chunk_text(raw_text, chunk_size=500, overlap=50)
    
    file_name = os.path.basename(file_path)
    ids = [f"{file_name}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )
    print(f"Successfully ingested {len(chunks)} chunks from '{file_name}' into ChromaDB!")
>>>>>>> ee4b3754dc03a171c2fb3c3c644a2fe4739e6cb1

# to make the system dynamic, in case we take the pdf from the user.
import io
import os
from pypdf import PdfReader


def ingest_from_bytes(file_bytes: bytes, filename: str) -> int:
<<<<<<< HEAD

   file_name = os.path.basename(filename)

   if file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = extract_pdf_pages_from_reader(reader)
        chunk_entries: list[tuple[str, int | str]] = []
        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=500, overlap=50):
                chunk_entries.append((piece, page_num))
   elif file_name.endswith(".txt"):
        raw_text = file_bytes.decode("utf-8")
        chunk_entries = [
            (piece, "N/A") for piece in chunk_text(raw_text, chunk_size=500, overlap=50)
        ]
   else:
        raise ValueError("Unsupported file format")

   if not chunk_entries:
        raise ValueError("No readable text could be extracted from the file.")

   return store_chunks(file_name=file_name, chunk_entries=chunk_entries)
=======
    """
    Ingests raw uploaded bytes from FastAPI directly into ChromaDB.
    """
    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        raw_text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    elif filename.endswith(".txt"):
        raw_text = file_bytes.decode("utf-8")
    else:
        raise ValueError("Unsupported file format")

    if not raw_text.strip():
        raise ValueError("No readable text could be extracted from the file.")

    chunks = chunk_text(raw_text, chunk_size=500, overlap=50)
    
    file_name = os.path.basename(filename)
    ids = [f"{file_name}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )
    return len(chunks)
>>>>>>> ee4b3754dc03a171c2fb3c3c644a2fe4739e6cb1


def semantic_search(query: str, top_k: int = 3) -> list[str]:

    chroma_client = chromadb.PersistentClient(path="../02_vector_database/my_chroma_db")

    collection = chroma_client.get_or_create_collection(name="pdf_documents")

    results = collection.query(query_texts=[query], n_results=top_k)

    retrieved_chunks = results["documents"][0]

    return retrieved_chunks

def generate_rag_answer(query: str, context_text: str) -> str:
    system_instruction = (
        "You are an assistant for answering questions based strictly on provided context. "
        "If you do not know the answer based on the context, say 'I cannot find the answer in the provided documents.' "
        "Do not use outside knowledge."
    )

    user_prompt = f"""Context:
{context_text}

Question: {query}
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,  
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    
    ingest_document("sample.pdf") 

    ##print("\n--- DB Verification ---")
    ##print("Total chunks stored:", collection.count())
    ##print("Sample retrieved chunk:", collection.peek(limit=1))

    #sample_query = "What are the main diplomatic and economic challenges?"
    #chunks = semantic_search(sample_query, top_k=3)

    #print(f"Retrieved {len(chunks)} chunks for query: '{sample_query}'\n")
    #for i, chunk in enumerate(chunks, 1):
        #print(f"--- Chunk {i} ---")
        #print(chunk)
        #print()

    user_query = "What are the main diplomatic and economic challenges?"
    chunks = semantic_search(user_query, top_k=3)
    context = "\n\n---\n\n".join(chunks) #formatting

    answer = generate_rag_answer(user_query, context)

    # C. Output
    print(f"\nQuestion: {user_query}\n")
    print(f"RAG Answer:\n{answer}")

