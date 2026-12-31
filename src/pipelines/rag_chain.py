from langchain_core.runnables import RunnableLambda, RunnableBranch
from langchain_core.output_parsers import StrOutputParser

from src.embeddings.embedding_model import embed_query
from src.retrieval.retriever import retrieve_documents


REFUSAL_MESSAGE = (
    "The requested information is not available in the provided regulations."
)


def format_context(documents):
    """Format retrieved documents with their page references"""

    context_parts = []

    for i, document in enumerate(documents, 1):
        page = document["metadata"].get("page_label", "Unknown")

        context_parts.append(f"Passage {i}\nPage: {page}\n{document['content']}")

    return "\n\n".join(context_parts)


def create_rag_chain(embedding_model, collection, prompt, llm):
    """Create the RAG pipeline using LCEL."""

    def retrieve(question):
        query_embedding = embed_query(embedding_model, question)

        documents = retrieve_documents(collection, query_embedding)

        return {"question": question, "documents": documents}

    answer_chain = (
        RunnableLambda(
            lambda data: {
                "context": format_context(data["documents"]),
                "question": data["question"],
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    rag_chain = RunnableLambda(retrieve) | RunnableBranch(
        (lambda data: not data["documents"], RunnableLambda(lambda _: REFUSAL_MESSAGE)),
        answer_chain,
    )

    return rag_chain
