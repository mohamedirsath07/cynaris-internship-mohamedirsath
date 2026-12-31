import argparse
import os
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from models.langchain_memory_lesson import (
    calculator as calculate_expression,
    web_search_stub,
)


class _OfflineToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(
        self,
        tools: Sequence[Any],
        **kwargs: Any,
    ) -> "_OfflineToolCallingModel":
        return self


@tool("calculator")
def calculator_tool(expression: str) -> str:
    """Evaluate a basic arithmetic expression."""
    return calculate_expression(expression)


@tool("web_search_stub")
def web_search_tool(query: str) -> str:
    """Search the offline web-search stub for a query."""
    return web_search_stub(query)


def build_agent(model: BaseChatModel | None = None) -> Runnable[Any, Any]:
    if model is None:
        model = ChatOllama(
            model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
            temperature=0,
        )
    return create_agent(
        model=model,
        tools=[calculator_tool, web_search_tool],
        system_prompt=(
            "Choose exactly one available tool for each request. "
            "Use calculator for arithmetic and web_search_stub for search queries."
        ),
    )


def _parse_task(task: str) -> tuple[str, str, str]:
    action, separator, argument = task.partition(":")
    if not separator or not argument.strip():
        raise ValueError("Tasks must use 'calculate: expression' or 'search: query'.")

    action = action.strip().lower()
    argument = argument.strip()
    if action == "calculate":
        return "calculator", "expression", argument
    if action == "search":
        return "web_search_stub", "query", argument
    raise ValueError(f"Unknown agent action: {action}")


def _offline_model(tool_name: str, argument_name: str, argument: str) -> BaseChatModel:
    return _OfflineToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": {argument_name: argument},
                        "id": "offline-tool-call",
                    }
                ],
            ),
            AIMessage(content="Task completed."),
        ]
    )


def run_agent_task(
    task: str,
    agent: Runnable[Any, Any] | None = None,
) -> dict[str, str]:
    tool_name, argument_name, argument = _parse_task(task)
    if agent is None:
        agent = build_agent(_offline_model(tool_name, argument_name, argument))

    result = agent.invoke(
        {"messages": [{"role": "user", "content": task}]}
    )
    tool_results = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    if not tool_results or not tool_results[-1].name:
        raise RuntimeError("The LangChain agent completed without calling a tool.")

    tool_result = tool_results[-1]
    return {
        "task": task,
        "tool": tool_result.name,
        "result": str(tool_result.content),
    }


def run_agent_demo(
    agent: Runnable[Any, Any] | None = None,
) -> list[dict[str, str]]:
    tasks = [
        "calculate: 12 * 4",
        "search: LangChain ReAct agents",
        "calculate: (18 + 6) / 3",
    ]
    return [run_agent_task(task, agent) for task in tasks]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangChain tools demo.")
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use the local Ollama model for tool selection instead of the offline demo.",
    )
    args = parser.parse_args()
    agent = build_agent() if args.ollama else None
    for result in run_agent_demo(agent):
        print(f"{result['tool']}: {result['result']}")


if __name__ == "__main__":
    main()
