from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_embedding_model() -> SentenceTransformer:
    """load the pretrained embedding model"""
    return SentenceTransformer(MODEL_NAME)
