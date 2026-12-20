import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
import torch
import requests
import os

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent.parent

MODEL_URL = os.getenv(
    "MODEL_URL",
    "http://localhost:5002/invocations"
)


class RAGEngine:

    def __init__(self):
        self.encoder = SentenceTransformer(
            str(ROOT / "models/embedding"),
            device="cpu"
        )

        self.client = (
        chromadb.HttpClient(
            host=os.environ["CHROMA_HOST"],
            port=int(os.getenv("CHROMA_PORT", "8000"))
        )
        if os.getenv("CHROMA_HOST")
        else chromadb.PersistentClient(
            path=str(ROOT / "chroma_data")
        )
    )

        self.collection = self.client.get_collection(
            name="realestate",
            embedding_function=None
        )

    def ask(self, question):

        embedding = self.encoder.encode(
            [question],
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=embedding,
            n_results=2
        )

        documents = results["documents"][0]
        metadata = results["metadatas"][0]

        context = "\n\n".join(
            f"PDF Page {meta['page']}:\n{doc}"
            for doc, meta in zip(documents, metadata)
        )

        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer using only the context. "
            "Mention relevant sections and pages."
        )

        response = requests.post(
            MODEL_URL,
            json={
                "dataframe_records": [
                    {"prompt": prompt}
                ]
            },
            timeout=600
        )

        response.raise_for_status()

        answer = response.json()["predictions"][0]

        return {
            "answer": answer,
            "sources": sorted(
                set(m["page"] for m in metadata)
            )
        }
