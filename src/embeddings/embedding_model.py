from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_embedding_model() -> SentenceTransformer:
    """load the pretrained embedding model"""
    return SentenceTransformer(MODEL_NAME)


def embed_documents(
    model: SentenceTransformer,
    texts: list[str]
) -> np.ndarray:
    """Convert multiple documents into normalized embeddings"""

    return model.encode(
        texts,
        normalize_embeddings=True,
    )


def embed_query(
    model: SentenceTransformer,
    query: str 
) -> np.ndarray:
    """convert a user query into normalized embedding"""

    return model.encode(
        query,
        normalize_embeddings=True,
    )