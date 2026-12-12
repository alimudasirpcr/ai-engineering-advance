import os
import uuid
from dataclasses import dataclass

import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware,
    dynamic_prompt, ModelRequest,
)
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


SYSTEM_PROMPT = """You are a careful medical information assistant.
For medical questions, use search_medical_docs and answer only from its sources, citing them.
If the user tells you a lasting fact about themselves, save it with save_memory.
Use what you know about the user when it matters for the answer.
If the sources do not contain enough information, say so."""


@dynamic_prompt
def with_memories(request: ModelRequest) -> str:
    namespace = ("memories", request.runtime.context.user_id)
    facts = [item.value["fact"] for item in request.runtime.store.search(namespace)]
    known = "\n".join(f"- {fact}" for fact in facts) or "- nothing yet"
    return f"{SYSTEM_PROMPT}\n\nWhat you know about this user:\n{known}"


def build_agent(checkpointer, store, middleware=()):
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    return create_agent(
        model=llm,
        tools=[search_medical_docs, save_memory],
        checkpointer=checkpointer,
        store=store,
        context_schema=Context,
        middleware=[
            with_memories,
            ToolCallLimitMiddleware(tool_name="search_medical_docs", run_limit=2),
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
        agent = build_agent(checkpointer, store, middleware=[
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
        ])

        print("Thread A:", ask(agent, "thread-a", "u1",
                               "Remember that I'm allergic to penicillin."))
        print("Thread B:", ask(agent, "thread-b", "u1",
                               "Which antibiotics should I be careful with?"))
        print("Thread C:", ask(agent, "thread-c", "u1",
                               "Do I have any allergies you know about?"))
        print("Thread D:", ask(agent, "thread-d", "u2",
                               "Do I have any allergies you know about?"))


if __name__ == "__main__":
    main()
