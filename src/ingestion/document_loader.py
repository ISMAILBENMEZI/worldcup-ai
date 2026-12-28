from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_document(file_path: str) -> list[Document]:
    """load the required pages from a pdf document"""

    pdf_path = Path(file_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"pdf file not found: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    if len(documents) < 72:
        raise ValueError("pdf must contain at least 72 pages")

    selected_documents = documents[7:72]

    return selected_documents
