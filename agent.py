import os
from langgraph.graph import StateGraph, START, END
from utils.state import AgentState
from utils.nodes import (
    agent,
    human_review,
    route_after_llm,
    route_before_llm,
    summarize,
)
from utils.tools import TOOLS, handle_tool_error
from langgraph.prebuilt import ToolNode


def build_agent():
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("human_review", human_review)
    builder.add_node(
        "tools",
        ToolNode(TOOLS, handle_tool_errors=handle_tool_error),
    )
    builder.add_node("summarize", summarize)

    builder.add_conditional_edges(START, route_before_llm)
    builder.add_conditional_edges("agent", route_after_llm)
    builder.add_edge("summarize", "agent")
    builder.add_edge("tools", "agent")

    # LangSmith Agent Server injects its own managed Postgres checkpointer automatically
    if os.environ.get("USE_LOCAL_CHECKPOINTER") == "true":
        from db.pg_checkpointer import get_checkpointer

        return builder.compile(checkpointer=get_checkpointer())

    return builder.compile()


graph = build_agent()
