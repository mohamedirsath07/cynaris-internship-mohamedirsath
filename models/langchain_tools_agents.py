from models.langchain_memory_lesson import calculator, web_search_stub


def run_agent_task(task: str) -> dict[str, str]:
    action, separator, argument = task.partition(":")
    if not separator or not argument.strip():
        raise ValueError("Tasks must use 'calculate: expression' or 'search: query'.")

    action = action.strip().lower()
    argument = argument.strip()
    if action == "calculate":
        return {"task": task, "tool": "calculator", "result": calculator(argument)}
    if action == "search":
        return {"task": task, "tool": "web_search_stub", "result": web_search_stub(argument)}
    raise ValueError(f"Unknown agent action: {action}")


def run_agent_demo() -> list[dict[str, str]]:
    tasks = [
        "calculate: 12 * 4",
        "search: LangChain ReAct agents",
        "calculate: (18 + 6) / 3",
    ]
    return [run_agent_task(task) for task in tasks]


if __name__ == "__main__":
    for result in run_agent_demo():
        print(f"{result['tool']}: {result['result']}")
