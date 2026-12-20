from metrics import monitor_inference, HEALTH
from pathlib import Path
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama
import chromadb
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent.parent

class RAGEngine:
    def __init__(self):
        self.encoder = SentenceTransformer(
            str(ROOT / "models/embedding"),
            device="cpu"
        )

        self.client = chromadb.PersistentClient(
            path=str(ROOT / "chroma_data")
        )

        self.collection = self.client.get_collection(
            name="realestate",
            embedding_function=None
        )

        self.llm = Llama(
            model_path=str(
                ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
            ),
            n_ctx=2048,
            n_threads=4,
            n_batch=64,
            n_gpu_layers=0,
            verbose=False
        )

        HEALTH.set(1)

    @monitor_inference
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
            f"PDF Page {m['page']}:\n{d}"
            for d, m in zip(documents, metadata)
        )

        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Punjab property law assistant. "
                        "Answer using only the provided context. "
                        "Prefer amended legal provisions. "
                        "Mention relevant sections and pages."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question: {question}"
                    )
                }
            ],
            max_tokens=150,
            temperature=0.1
        )

        return {
            "answer": response["choices"][0]["message"]["content"],
            "sources": sorted(set(m["page"] for m in metadata))
        }
