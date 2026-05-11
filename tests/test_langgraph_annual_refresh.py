from __future__ import annotations

import unittest

from src.pole_inspection.workflows import langgraph_annual_refresh


class LangGraphAnnualRefreshTest(unittest.TestCase):
    def test_build_annual_refresh_graph_raises_helpful_error_without_langgraph(self) -> None:
        with self.assertRaisesRegex(ImportError, "LangGraph is not installed"):
            langgraph_annual_refresh.build_annual_refresh_graph()


if __name__ == "__main__":
    unittest.main()
