TOP_K = 5
DISTANCE_THRESHOLD = 0.40


def retrieve_documents(
    collection,
    query_embedding,
    top_k: int = TOP_K,
    distance_threshold: float = DISTANCE_THRESHOLD,
):
    """retrieve relevent documents from chtomaDB"""

    results = collection.query(
        query_embeddings=[query_embedding.tolist()], n_results=top_k
    )

    retrieved_documents = []

    for i, distance in enumerate(results["distances"][0]):
        if distance <= distance_threshold:
            retrieved_documents.append(
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": distance,
                }
            )
    return retrieved_documents
