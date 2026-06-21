import os
import unittest
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

try:
    from backend.submission.macro_specialist import MacroSpecialist
except ModuleNotFoundError:
    from submission.macro_specialist import MacroSpecialist


load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


class DummyFredClient:
    pass


@unittest.skipUnless(os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY is required")
class OpenAISmokeTest(unittest.TestCase):
    def test_openai_builds_a_fred_search_plan(self):
        specialist = MacroSpecialist(fred_client=DummyFredClient())

        raw_plan = specialist.planner_chain.invoke(
            {"question": "What is the current GDP of the US?", "today": date.today().isoformat()}
        )
        plan = specialist._normalize_plan(specialist._parse_json(raw_plan))

        self.assertTrue(plan["search_queries"])
        self.assertIsInstance(plan["needs_chart"], bool)
        self.assertIn("observation_start", plan)
        self.assertIn("observation_end", plan)


if __name__ == "__main__":
    unittest.main()
