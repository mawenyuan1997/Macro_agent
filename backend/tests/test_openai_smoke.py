import os
import unittest
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

try:
    from backend.submission.macro_specialist import FredClient, MacroSpecialist
except ModuleNotFoundError:
    from submission.macro_specialist import FredClient, MacroSpecialist


load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


@unittest.skipUnless(
    os.environ.get("OPENAI_API_KEY") and os.environ.get("FRED_API_KEY"),
    "OPENAI_API_KEY and FRED_API_KEY are required",
)
class OpenAISmokeTest(unittest.TestCase):
    def test_openai_builds_a_fred_search_plan(self):
        specialist = MacroSpecialist(data_source_clients=[])

        raw_plan = specialist.planner_chain.invoke(
            {"question": "What is the current GDP of the US?", "today": date.today().isoformat()}
        )
        plan = specialist._normalize_plan(specialist._parse_json(raw_plan))

        data_requests = plan.get("data_requests") or []
        search_queries = plan.get("search_queries") or []
        self.assertTrue(data_requests or search_queries)
        self.assertIsInstance(plan["needs_chart"], bool)
        self.assertIn("observation_start", plan)
        self.assertIn("observation_end", plan)

    def test_ask_real_gdp_uses_latest_fred_value(self):
        specialist = MacroSpecialist()
        expected = FredClient().observations("GDPC1", limit=1)
        latest = specialist._latest_observation(expected)
        self.assertIsNotNone(latest)

        response = specialist.ask("What is the current real GDP of the US?")
        series_ids = {series.id for series in response.series}

        self.assertIn("GDPC1", series_ids)
        self.assertIn("GDPC1", response.answer)
        self.assertTrue(
            self._answer_contains_value(response.answer, latest["value"]),
            msg=f"Expected latest GDPC1 value {latest['value']} in answer: {response.answer}",
        )

    @staticmethod
    def _answer_contains_value(answer: str, value: float) -> bool:
        compact_answer = answer.replace(",", "")
        candidates = {
            f"{value}",
            f"{value:.1f}",
            f"{value:.2f}",
            f"{value:.3f}",
            f"{value / 1000:.2f}",
            f"{value / 1000:.3f}",
        }
        return any(candidate in compact_answer for candidate in candidates)


if __name__ == "__main__":
    unittest.main()
