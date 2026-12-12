import hashlib

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retriever import vector_store


def read_pdf(file_path):
    docs = []
    reader = PdfReader(file_path)
    for i, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i + 1},
        )
        docs.append(doc)
    return docs


def generate_ids(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def main():
    docs = read_pdf("symptoms.pdf")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10
    )
    chunks = splitter.split_documents(docs)
    ids = generate_ids(chunks)
    vector_store.add_documents(chunks, ids=ids)
    print(f"{len(docs)} pages, {len(chunks)} chunks stored")


if __name__ == "__main__":
    main()
