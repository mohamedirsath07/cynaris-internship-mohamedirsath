from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    messages: list[tuple[str, str]] = field(default_factory=list)

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        self.messages.append(("Human", user_message))
        self.messages.append(("AI", assistant_message))

    def history(self) -> str:
        return "\n".join(f"{role}: {text}" for role, text in self.messages)


def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not expression or not set(expression).issubset(allowed):
        return "Unsupported expression"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Calculation error: {exc}"


def web_search_stub(query: str) -> str:
    return f"Search stub for: {query}"


def run_memory_demo() -> ConversationMemory:
    memory = ConversationMemory()
    prompts = [
        ("My name is Alex.", "Nice to meet you, Alex."),
        ("What is my name?", "Your name is Alex."),
        ("Calculate 12 * 4.", "The result is 48."),
        ("Repeat my name.", "Alex."),
        ("What was the calculator result?", "The result was 48."),
    ]
    for user_message, assistant_message in prompts:
        memory.add_turn(user_message, assistant_message)
    return memory


if __name__ == "__main__":
    memory = run_memory_demo()
    print(memory.history())
    print(f"\nTurns verified: {len(memory.messages) // 2}")
    print(f"Calculator: {calculator('12 * 4')}")
    print(web_search_stub("LangChain memory"))
