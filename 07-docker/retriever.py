import bm25s
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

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

data = vector_store.get()
chunks = [Document(page_content=text, metadata=meta)
          for text, meta in zip(data["documents"], data["metadatas"])]
bm25 = bm25s.BM25()
bm25.index(bm25s.tokenize([c.page_content for c in chunks], stopwords="en", show_progress=False),
           show_progress=False)


def vector_search(query, k=3):
    results = vector_store.similarity_search_with_score(query, k=k)
    return [doc for doc, score in results]


def bm25_search(query, k=3):
    tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
    results, scores = bm25.retrieve(tokens, k=k, show_progress=False)
    return [chunks[i] for i in results[0]]


def rrf(*ranked_lists, c=60):
    scores, docs = {}, {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1 / (c + rank)
            docs[key] = doc
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


def rerank(query, docs, k=3):
    ranked = reranker.rank(query, [d.page_content for d in docs], top_k=k)
    return [docs[r["corpus_id"]] for r in ranked]


def retrieve(query, k=3):
    candidates = rrf(vector_search(query, 20), bm25_search(query, 20))[:20]
    return rerank(query, candidates, k)
