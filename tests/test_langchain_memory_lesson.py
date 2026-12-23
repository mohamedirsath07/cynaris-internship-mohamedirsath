import unittest

from models.langchain_memory_lesson import (
    ConversationMemory,
    calculator,
    run_memory_demo,
    web_search_stub,
)


class LangChainMemoryLessonTest(unittest.TestCase):
    def test_five_turn_history_is_retained(self):
        memory = run_memory_demo()
        self.assertEqual(len(memory.messages), 10)
        self.assertIn("Human: My name is Alex.", memory.history())
        self.assertIn("AI: The result was 48.", memory.history())

    def test_calculator_and_search_stub(self):
        self.assertEqual(calculator("12 * 4"), "48")
        self.assertEqual(web_search_stub("memory"), "Search stub for: memory")

    def test_calculator_rejects_code(self):
        self.assertEqual(calculator("__import__('os')"), "Unsupported expression")


if __name__ == "__main__":
    unittest.main()
