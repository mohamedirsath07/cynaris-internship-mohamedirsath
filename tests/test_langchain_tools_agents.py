import unittest

from models.langchain_tools_agents import run_agent_demo, run_agent_task


class LangChainToolsAgentsTest(unittest.TestCase):
    def test_demo_runs_three_tasks_with_both_tools(self):
        results = run_agent_demo()
        self.assertEqual(len(results), 3)
        self.assertEqual(
            {result["tool"] for result in results},
            {"calculator", "web_search_stub"},
        )
        self.assertEqual(results[0]["result"], "48")
        self.assertEqual(
            results[1]["result"],
            "Search stub for: LangChain ReAct agents",
        )
        self.assertEqual(results[2]["result"], "8.0")

    def test_invalid_agent_task_is_rejected(self):
        with self.assertRaises(ValueError):
            run_agent_task("open: unknown tool")

    def test_missing_task_argument_is_rejected(self):
        with self.assertRaises(ValueError):
            run_agent_task("search:")


if __name__ == "__main__":
    unittest.main()
