import json
import logging
import os
import time
from contextlib import asynccontextmanager, ExitStack

import dotenv
import groq
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain.agents.middleware import ModelRetryMiddleware, ModelCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app_agent import build_agent, Context

dotenv.load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("chat")

PRICE_IN, PRICE_OUT = 0.17 / 1_000_000, 0.36 / 1_000_000  # gpt-oss-20b on Groq
set_llm_cache(InMemoryCache())
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with ExitStack() as stack:
        db_url = os.getenv("DATABASE_URL")
        if db_url:
            from langgraph.checkpoint.postgres import PostgresSaver
            from langgraph.store.postgres import PostgresStore
            checkpointer = stack.enter_context(PostgresSaver.from_conn_string(db_url))
            store = stack.enter_context(PostgresStore.from_conn_string(db_url))
            checkpointer.setup()
            store.setup()
        else:
            checkpointer, store = InMemorySaver(), InMemoryStore()
        state["agent"] = build_agent(checkpointer, store, middleware=[
            ModelRetryMiddleware(
                max_retries=3, backoff_factor=2.0, initial_delay=1.0,
                retry_on=(groq.RateLimitError, groq.InternalServerError,
                          groq.APIConnectionError, groq.APITimeoutError),
                on_failure="error",
            ),
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
        ])
        yield


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str
    thread_id: str
    message: str


def this_turn(messages):
    turn = []
    for m in reversed(messages):
        if m.type == "human":
            break
        if m.type == "ai" and m.usage_metadata:
            turn.append(m.usage_metadata)
    return turn


@app.post("/chat")
def chat(req: ChatRequest):
    start = time.perf_counter()
    result = state["agent"].invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config={"configurable": {"thread_id": req.thread_id}},
        context=Context(user_id=req.user_id),
    )
    calls = this_turn(result["messages"])
    paid = [u for u in calls if u.get("total_cost") != 0]  # cache hits carry total_cost 0
    tokens_in = sum(u["input_tokens"] for u in paid)
    tokens_out = sum(u["output_tokens"] for u in paid)
    cost = tokens_in * PRICE_IN + tokens_out * PRICE_OUT
    latency_ms = round(1000 * (time.perf_counter() - start))
    record = {"user_id": req.user_id, "latency_ms": latency_ms, "model_calls": len(calls),
              "cache_hits": len(calls) - len(paid), "tokens": tokens_in + tokens_out,
              "cost_usd": round(cost, 6)}
    log.info(json.dumps(record))
    return {"answer": result["messages"][-1].content, **record}
