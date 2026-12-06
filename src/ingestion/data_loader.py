from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from src.utils.helpers import get_logger

log = get_logger("ingestion")


class DataLoader:

    def load_all_pdfs(self, pdf_dir: str | Path) -> list[Document]:
        """Load every PDF directly inside a folder."""
        pdf_files = sorted(Path(pdf_dir).glob("*.pdf"))
        log.info(f"Found {len(pdf_files)} PDF files in {pdf_dir}")
        return self.load_pdfs(pdf_files)

    def load_pdfs(self, paths: list[str | Path]) -> list[Document]:
        """Load the given PDF files. A file that fails is logged and skipped."""
        all_documents = []
        for path in map(Path, paths):
            try:
                documents = PyMuPDFLoader(path).load()
                for doc in documents:
                    doc.metadata["source_file"] = path.name
                    doc.metadata["file_type"] = "pdf"
                all_documents.extend(documents)
                log.info(f"Loaded {len(documents)} pages from {path.name}")
            except Exception:
                log.exception(f"Failed to load {path.name}")
        return all_documents
