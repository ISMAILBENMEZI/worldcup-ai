import chromadb

COLLECTION_NAME = "worldcup_regulations"


def get_chroma_client(presist_directory: str = "./storage/chroma_db"):
    """create a presistent chromadb client"""

    return chromadb.PersistentClient(path=presist_directory)


def get_or_create_collection(client):
    """get an exsting collection or create a new one"""

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    collection,
    chunks: list,
    embeddings,
):
    """store chunks embeddings snd metadata in chromadb"""

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    documents = [chunk.page_content for chunk in chunks]

    metadatas = [chunk.metadata for chunk in chunks]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    return collection.count()
