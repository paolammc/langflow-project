import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up Arize OpenTelemetry tracing
from arize_otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

# Register Arize tracer
tracer_provider = register(
    space_id=os.getenv("ARIZE_SPACE_ID"),
    api_key=os.getenv("ARIZE_API_KEY"),
    project_name="problem_first_ai",
    endpoint=os.getenv("ARIZE_COLLECTOR_ENDPOINT", "https://otlp.arize.com"),
)

# Instrument LangChain
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# LangChain and LangGraph imports
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add


# Define the state
class State(TypedDict):
    messages: Annotated[list, add]


# Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    api_key=os.getenv("OPENAI_API_KEY"),
)


# Define the chatbot node
def chatbot(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# Build the graph
def build_graph():
    graph = StateGraph(State)
    graph.add_node("chatbot", chatbot)
    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)
    return graph.compile()


def main():
    # Build the graph
    app = build_graph()

    print("Problem-First AI Assistant")
    print("Type 'quit' to exit.\n")

    messages = []

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Add user message
        messages.append({"role": "user", "content": user_input})

        # Run the graph
        result = app.invoke({"messages": messages})

        # Get the assistant's response
        assistant_message = result["messages"][-1]
        print(f"\nAssistant: {assistant_message.content}\n")

        # Update messages for context
        messages = result["messages"]


if __name__ == "__main__":
    main()
