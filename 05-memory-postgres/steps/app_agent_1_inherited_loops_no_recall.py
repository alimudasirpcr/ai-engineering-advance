import os
import uuid
from dataclasses import dataclass

import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

from retriever import retrieve
from rag_answer import format_context

dotenv.load_dotenv()


@dataclass
class Context:
    user_id: str


@tool
def search_medical_docs(query: str) -> str:
    """Search the medical symptoms reference. Use it for any question about diseases or symptoms.

    Args:
        query: What to look up, for example "asthma symptoms".
    """
    return format_context(retrieve(query))


@tool
def save_memory(fact: str, runtime: ToolRuntime[Context]) -> str:
    """Save a lasting fact about the user, such as an allergy or a condition.

    Args:
        fact: The fact to remember, in one short sentence.
    """
    namespace = ("memories", runtime.context.user_id)
    runtime.store.put(namespace, str(uuid.uuid4()), {"fact": fact})
    return "Saved."


@tool
def recall_memories(runtime: ToolRuntime[Context]) -> str:
    """Recall everything saved about the user. Use it before giving personal advice."""
    items = runtime.store.search(("memories", runtime.context.user_id))
    return "\n".join(item.value["fact"] for item in items) or "Nothing saved yet."


SYSTEM_PROMPT = """You are a careful medical information assistant.
For medical questions, use search_medical_docs and answer only from its sources, citing them.
If the user tells you a lasting fact about themselves, save it with save_memory.
Before answering a personal question, call recall_memories.
If the sources do not contain enough information, say so."""


def build_agent(checkpointer, store, middleware=()):
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    return create_agent(
        model=llm,
        tools=[search_medical_docs, save_memory, recall_memories],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        store=store,
        context_schema=Context,
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("tokens", 4000),
                keep=("messages", 10),
            ),
            *middleware,
        ],
    )


def ask(agent, thread_id, user_id, text):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread_id}},
        context=Context(user_id=user_id),
    )
    return response["messages"][-1].content


def main():
    db_url = os.environ["DATABASE_URL"]
    with (PostgresSaver.from_conn_string(db_url) as checkpointer,
          PostgresStore.from_conn_string(db_url) as store):
        checkpointer.setup()
        store.setup()
        agent = build_agent(checkpointer, store)

        print("Thread A:", ask(agent, "thread-a", "u1",
                               "Remember that I'm allergic to penicillin."))
        print("Thread B:", ask(agent, "thread-b", "u1",
                               "Which antibiotics should I be careful with?"))


if __name__ == "__main__":
    main()
