import dotenv
from langchain_groq import ChatGroq

from retriever import retrieve

dotenv.load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

SYSTEM_PROMPT = """You are a careful medical information assistant.
Answer ONLY using the sources provided below.
Do not rely on your own medical knowledge.
Do not make things up.
If the sources do not contain enough information,
say clearly: "I don't have enough information to answer that."
Cite your sources, for example: (Source 1).

Sources:
{context}
"""


def format_context(docs):
    parts = []
    for i, doc in enumerate(docs):
        parts.append(
            f"Source {i + 1} | page {doc.metadata.get('page', '?')}\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def answer(question):
    docs = retrieve(question)
    context = format_context(docs)
    messages = [
        ("system", SYSTEM_PROMPT.format(context=context)),
        ("human", question),
    ]
    response = llm.invoke(messages)
    return response.content, context


if __name__ == "__main__":
    text, _ = answer("What are the symptoms of asthma?")
    print(text)
