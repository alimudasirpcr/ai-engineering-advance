# Part 1's last agent file, recreated from the video (agent + tools + Postgres checkpointer).
# Not run in Part 2: it needs TAVILY_API_KEY, langchain-tavily and the Part 1 Postgres.
import os

import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langgraph.checkpoint.postgres import PostgresSaver

dotenv.load_dotenv()


@tool
def get_weather(city: str) -> dict:
    """Get the current weather for a city."""
    return {"city": city, "weather": "Sunny, 22°C"}


search_tool = TavilySearch(max_results=1)


class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool],
            system_prompt="Give short answers.",
            checkpointer=checkpointer,
        )

    def chat_loop(self):
        active_session = "session_1"
        while True:
            user_input = input(
                f"[{active_session}] Type q to quit or type ch to change sessions: "
            ).strip().lower()
            if user_input == "q":
                print("Good luck")
                break
            if user_input == "ch":
                if active_session == "session_1":
                    active_session = "session_2"
                else:
                    active_session = "session_1"
                continue
            config = {"configurable": {"thread_id": active_session}}
            response = self.agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config=config,
            )
            print(response["messages"][-1].content)


def main():
    db_url = os.environ["DATABASE_URL"]
    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        agent = Agent(checkpointer)
        agent.chat_loop()


if __name__ == "__main__":
    main()
