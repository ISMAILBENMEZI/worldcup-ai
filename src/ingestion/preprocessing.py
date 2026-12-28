import re
from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """clean unnecessary space and empty lines"""

    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_documents(documents: list[Document]) -> list[Document]:
    """Clean document content while preserving metadata"""

    cleaned_documents = []

    for document in documents:
        cleaned_text = clean_text(document.page_content)

        cleaned_document = Document(
            page_content=cleaned_text, metadata=document.metadata.copy()
        )

        cleaned_documents.append(cleaned_document)

    return cleaned_documents
