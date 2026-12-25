from agent import graph
from utils.helpers import human_massage
from langgraph.types import Command
import sys

user_id = sys.argv[1]

print(f"Starting agent for User id : {user_id}")

config = {
    "configurable": {
        "thread_id": f"user-{user_id}",
        "user_id": user_id,
    }
}

while True:
    user_input = input("You: ")

    if user_input.strip().lower() in ["!exit", "exit", "quit"]:
        print("Ending conversation")
        break

    if user_input == "":
        continue

    response = graph.invoke({"messages": human_massage(user_input)}, config)

    while response.get("__interrupt__"):
        review = response["__interrupt__"][0].value
        print(f"\nReview Requested : {review['action']} with args {review['args']}")
        decision = input(f"{review['question']}").strip()
        response = graph.invoke(Command(resume=decision), config)

    print(f"AI: {response['messages'][-1].content}\n")
