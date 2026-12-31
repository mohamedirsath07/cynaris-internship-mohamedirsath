import unittest

from app import app


class LangChainToolsLessonRouteTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_tools_and_agents_lesson_renders(self):
        response = self.client.get("/candidate/learn/lesson/675")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"W6D3: LangChain Tools &amp; Agents", response.data)
        self.assertIn(b"Self-Reasoning Agents with Tools", response.data)
        self.assertIn(b"Day 3", response.data)
        self.assertNotIn(b"Week 6 Day 1", response.data)

    def test_agent_demo_endpoint_returns_three_tool_tasks(self):
        response = self.client.get("/api/lesson/675/run")
        self.assertEqual(response.status_code, 200)
        results = response.get_json()
        self.assertEqual(len(results), 3)
        self.assertEqual(
            {result["tool"] for result in results},
            {"calculator", "web_search_stub"},
        )


if __name__ == "__main__":
    unittest.main()
