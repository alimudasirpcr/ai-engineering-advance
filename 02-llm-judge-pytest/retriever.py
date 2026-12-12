from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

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


def vector_search(query, k=3):
    results = vector_store.similarity_search_with_score(query, k=k)
    return [doc for doc, score in results]


def retrieve(query, k=3):
    return vector_search(query, k)
