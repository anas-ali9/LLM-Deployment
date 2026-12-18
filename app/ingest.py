import os
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent.parent

print("Loading PDF...")
reader = PdfReader(ROOT / "data/realestate.pdf")

documents = []
metadata = []
ids = []

for page_num, page in enumerate(reader.pages, start=1):
    words = (page.extract_text() or "").split()

    for start in range(0, len(words), 180):
        chunk = " ".join(words[start:start + 220])

        if not chunk.strip():
            continue

        documents.append(chunk)
        metadata.append({"page": page_num})
        ids.append(f"page_{page_num}_chunk_{start}")

print(f"Pages: {len(reader.pages)}")
print(f"Chunks: {len(documents)}")

print("Loading embedding model...")
model = SentenceTransformer(
    str(ROOT / "models/embedding"),
    device="cpu"
)

embeddings = model.encode(
    documents,
    batch_size=8,
    normalize_embeddings=True,
    show_progress_bar=True
).tolist()

client = (
        chromadb.HttpClient(
            host=os.environ["CHROMA_HOST"],
            port=int(os.getenv("CHROMA_PORT", "8000"))
        )
        if os.getenv("CHROMA_HOST")
        else chromadb.PersistentClient(
            path=str(ROOT / "chroma_data")
        )
    )

collection = client.get_or_create_collection(
    name="realestate",
    embedding_function=None
)

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadata
)

print("Documents stored:", collection.count())
print("INGESTION SUCCESSFUL")
