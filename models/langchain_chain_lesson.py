import os
from typing import Any

from langchain_classic.memory import ConversationBufferMemory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama

from models.langchain_tools_agents import run_agent_demo


CHAIN_PROMPT = PromptTemplate.from_template(
    "You are a concise learning assistant. Explain {topic} in two clear sentences."
)
MEMORY_PROMPT = PromptTemplate.from_template(
    "Use the conversation history when it helps answer the user.\n"
    "Conversation history:\n{history}\n"
    "Human: {input}\n"
    "Assistant:"
)
MEMORY_TURNS = (
    "My name is Alex.",
    "What is my name?",
    "Calculate 12 * 4.",
    "Repeat my name.",
    "What was the calculator result?",
)


def _get_model(llm: Runnable[Any, Any] | None = None) -> Runnable[Any, Any]:
    if llm is not None:
        return llm
    return ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        temperature=0,
    )


def build_chain(
    llm: Runnable[Any, Any] | None = None,
) -> Runnable[Any, str]:
    """Build the PromptTemplate -> Ollama -> string output parser chain."""
    return CHAIN_PROMPT | _get_model(llm) | StrOutputParser()


def run_chain(topic: str, llm: Runnable[Any, Any] | None = None) -> str:
    if not topic.strip():
        raise ValueError("Topic must not be empty.")
    return build_chain(llm).invoke({"topic": topic})


def run_memory_demo(
    llm: Runnable[Any, Any] | None = None,
) -> tuple[ConversationBufferMemory, list[str]]:
    memory = ConversationBufferMemory(
        memory_key="history",
        input_key="input",
        output_key="output",
    )
    chain = MEMORY_PROMPT | _get_model(llm) | StrOutputParser()
    responses = []

    for user_input in MEMORY_TURNS:
        history = memory.load_memory_variables({})["history"]
        response = chain.invoke({"history": history, "input": user_input})
        memory.save_context({"input": user_input}, {"output": response})
        responses.append(response)

    return memory, responses


def main() -> None:
    print("Chain output:")
    print(run_chain("the difference between a prompt and a chain"))

    memory, responses = run_memory_demo()
    print(f"\nConversation turns retained: {len(responses)}")
    print(memory.buffer)

    print("\nTwo-tool agent tasks:")
    for result in run_agent_demo():
        print(f"{result['tool']}: {result['result']}")


if __name__ == "__main__":
    main()
