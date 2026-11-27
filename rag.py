# ⑧
# 暂时不接入 Agent，先独立测试，确保 RAG 本身工作正常。


import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# =========================
# 1. Project configuration
# =========================

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_FILE = BASE_DIR / "knowledge_base" / "textile_knowledge.json"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "textile_knowledge"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DEVICE = "cpu"


# =========================
# 2. Initialize components
# =========================

def load_embedding_model():
    """Load the local BGE embedding model."""
    print("[RAG] Loading BGE embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=EMBEDDING_DEVICE
    )

    print("[RAG] Embedding model loaded successfully.")
    return model


def get_chroma_collection():
    """Connect to the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


# =========================
# 3. Build knowledge base
# =========================

def build_knowledge_base():
    """Read knowledge documents, embed them and save to ChromaDB."""

    if not KNOWLEDGE_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {KNOWLEDGE_FILE}"
        )

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, list) or not documents:
        raise ValueError("Knowledge file must contain a non-empty JSON list.")

    ids = []
    texts = []
    metadatas = []

    for item in documents:
        required_fields = ["id", "category", "title", "content"]

        if not all(field in item for field in required_fields):
            raise ValueError(
                f"Invalid knowledge document: {item}"
            )

        ids.append(item["id"])

        # Combine title and content to improve retrieval.
        text = f"标题：{item['title']}\n内容：{item['content']}"
        texts.append(text)

        metadatas.append({
            "category": item["category"],
            "title": item["title"]
        })

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document IDs found.")

    print(f"[RAG] Loaded {len(texts)} knowledge documents.")

    model = load_embedding_model()

    print("[RAG] Generating document embeddings...")

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()

    collection = get_chroma_collection()

    # Upsert allows safe rebuilding without duplicate IDs.
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("[RAG] Knowledge base built successfully.")
    print(f"[RAG] Collection: {COLLECTION_NAME}")
    print(f"[RAG] Total stored documents: {collection.count()}")


# =========================
# 4. Retrieve relevant knowledge
# =========================

def retrieve_knowledge(query, top_k=3):
    """Retrieve the most relevant knowledge documents."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    model = load_embedding_model()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    collection = get_chroma_collection()

    total_count = collection.count()

    if total_count == 0:
        raise ValueError(
            "Knowledge base is empty. Please build it first."
        )

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_count),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_items = []

    for i in range(len(result["ids"][0])):
        retrieved_items.append({
            "id": result["ids"][0][i],
            "title": result["metadatas"][0][i]["title"],
            "category": result["metadatas"][0][i]["category"],
            "content": result["documents"][0][i],
            "distance": result["distances"][0][i]
        })

    return retrieved_items


# =========================
# 5. Command-line test
# =========================

def main():
    print("=" * 55)
    print("Textile AI Copilot - RAG Knowledge Base")
    print("=" * 55)

    build_knowledge_base()

    print("\n========== RETRIEVAL TEST ==========")

    test_query = "羽绒被为什么可能出现较高的退款率？"

    print(f"\nQuery: {test_query}")

    results = retrieve_knowledge(
        query=test_query,
        top_k=3
    )

    for index, item in enumerate(results, start=1):
        print(f"\n--- Result {index} ---")
        print(f"ID: {item['id']}")
        print(f"Title: {item['title']}")
        print(f"Category: {item['category']}")
        print(f"Distance: {item['distance']:.4f}")
        print(f"Content: {item['content']}")


if __name__ == "__main__":
    main()
