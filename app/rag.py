import os

if os.getenv("RAG_MODE", "remote").lower() == "local":
    from rag_local import RAGEngine
else:
    from rag_remote import RAGEngine
