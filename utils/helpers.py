from langchain.messages import HumanMessage


def human_massage(message: str) -> HumanMessage:
    return HumanMessage(content=message)
