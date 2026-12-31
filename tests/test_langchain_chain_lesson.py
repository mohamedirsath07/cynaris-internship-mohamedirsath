import unittest

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

from models.langchain_chain_lesson import (
    CHAIN_TOPICS,
    MEMORY_TURNS,
    build_chain,
    run_chain,
    run_chain_demo,
    run_memory_demo,
)


class LangChainChainLessonTest(unittest.TestCase):
    def test_default_chain_uses_prompt_ollama_and_string_parser(self):
        chain = build_chain()

        self.assertIsInstance(chain.steps[0], PromptTemplate)
        self.assertIsInstance(chain.steps[1], ChatOllama)
        self.assertIsInstance(chain.steps[2], StrOutputParser)

    def test_chain_formats_prompt_and_parses_model_output(self):
        chain_prompts = []

        def fake_llm(prompt):
            chain_prompts.append(prompt.to_string())
            return AIMessage(content="A prompt provides instructions.")

        result = run_chain(
            "what a prompt does",
            RunnableLambda(fake_llm),
        )

        self.assertEqual(result, "A prompt provides instructions.")
        self.assertIn("what a prompt does", chain_prompts[0])

    def test_chain_demo_runs_all_five_inputs(self):
        chain_prompts = []

        def fake_llm(prompt):
            chain_prompts.append(prompt.to_string())
            return AIMessage(content=f"Response {len(chain_prompts)}.")

        responses = run_chain_demo(RunnableLambda(fake_llm))

        self.assertEqual(len(responses), 5)
        self.assertEqual(len(chain_prompts), 5)
        for topic, prompt in zip(CHAIN_TOPICS, chain_prompts):
            self.assertIn(topic, prompt)

    def test_memory_chain_retains_context_across_five_turns(self):
        model_prompts = []

        def fake_llm(prompt):
            model_prompts.append(prompt.to_string())
            return AIMessage(content=f"Reply {len(model_prompts)}.")

        memory, responses = run_memory_demo(RunnableLambda(fake_llm))

        self.assertEqual(len(responses), 5)
        self.assertEqual(len(memory.chat_memory.messages), 10)
        self.assertIn("Human: My name is Alex.", model_prompts[1])
        self.assertIn("AI: Reply 1.", model_prompts[1])
        self.assertIn("Human: My name is Alex.", model_prompts[-1])
        self.assertIn("Human: What is my name?", model_prompts[-1])
        self.assertIn("AI: Reply 4.", model_prompts[-1])
        self.assertIn(MEMORY_TURNS[0], memory.buffer)
        self.assertIn(MEMORY_TURNS[-1], memory.buffer)

    def test_chain_rejects_empty_topic(self):
        with self.assertRaises(ValueError):
            run_chain("   ", RunnableLambda(lambda prompt: AIMessage(content="unused")))


if __name__ == "__main__":
    unittest.main()
