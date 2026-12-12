import hashlib
import os

import dotenv
from openai import OpenAI
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

dotenv.load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

vector_store = Chroma(
    collection_name="medical_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"},
)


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


def llm(query, context):
    system_prompt = f"""You are a careful medical information assistant.
Answer ONLY using the sources provided below.
Do not rely on your own medical knowledge.
Do not make things up.
If the sources do not contain enough information,
say clearly: "I don't have enough information to answer that."
Cite your sources, for example: (Source 1).

Sources:
{context}
"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.7,
    )
    return response.choices[0].message.content


def main():
    docs = read_pdf("symptoms.pdf")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10
    )
    chunks = splitter.split_documents(docs)
    ids = generate_ids(chunks)
    vector_store.add_documents(chunks, ids=ids)
    while True:
        user_input = input("Type q to quit: ").strip().lower()
        if user_input == "q":
            print("Good luck")
            break
        retrieved_chunks = vector_store.similarity_search_with_score(user_input, k=3)
        parts = []
        for i, (doc, score) in enumerate(retrieved_chunks):
            parts.append(
                f"Source {i + 1} | page {doc.metadata.get('page', '?')}"
                f" | retrieval score: {score:.3f}\n"
                f"{doc.page_content}"
            )
        context = "\n\n---\n\n".join(parts)
        answer = llm(user_input, context)
        print(answer)


if __name__ == "__main__":
    main()
