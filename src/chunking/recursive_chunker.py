from langchain_classic import text_splitter
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.chunking.base_chunker import BaseChunker


class RecursiveChunker(BaseChunker):
    def __init__(self,chunk_size,chunk_overlap) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, docs: list[Document]) -> list[Document]:
        recursive_text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n","\n"," ",""]
        )

        split_docs = recursive_text_splitter.split_documents(docs)
        print(f"Split {len(split_docs)} documents")
        return split_docs