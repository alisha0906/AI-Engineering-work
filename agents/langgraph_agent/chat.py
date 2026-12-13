"""A LangGraph chatbot with conversation memory persisted in MongoDB."""
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing import Annotated
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(model="gpt-4.1-mini", model_provider="openai")


class State(TypedDict):
    messages: Annotated[list, add_messages]  # new messages are appended, not overwritten


def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}


# FLOW: START -> chatbot -> END
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

DB_URL = os.getenv("MONGODB_URL", "mongodb://admin:admin@localhost:27017")

if __name__ == "__main__":
    # The checkpointer stores state per thread_id, giving the bot memory across calls.
    with MongoDBSaver.from_conn_string(DB_URL) as checkpointer:
        graph = graph_builder.compile(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": "demo"}}
        graph.invoke({"messages": [("user", "Hi, my name is Alisha")]}, config)
        result = graph.invoke({"messages": [("user", "What's my name?")]}, config)
        print(result["messages"][-1].content)
