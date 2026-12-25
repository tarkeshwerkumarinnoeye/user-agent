from langgraph.graph import MessagesState
from typing_extensions import NotRequired

# from langgraph.checkpoint.memory import MemorySaver
# memory = MemorySaver()


class AgentState(MessagesState):
    summary: NotRequired[str]
