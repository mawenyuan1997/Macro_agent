from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "macro-specialist-matplotlib"))

import matplotlib
import pandas as pd
import requests
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda
from openai import OpenAI

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env", override=False)
load_dotenv(override=False)


DEFAULT_MODEL = os.environ.get("MACRO_SPECIALIST_MODEL", "gpt-4o-mini")
FRED_BASE_URL = "https://api.stlouisfed.org/fred"


@dataclass(frozen=True)
class FredSeries:
    id: str
    title: str
    frequency: str
    units: str
    seasonal_adjustment: str
    popularity: int
    notes: str = ""


@dataclass(frozen=True)
class SpecialistResponse:
    answer: str
    series: list[FredSeries]
    sources: list[str]
    chart_path: str | None = None
    chart_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "series": [series.__dict__ for series in self.series],
            "sources": self.sources,
            "chart_path": self.chart_path,
            "chart_url": self.chart_url,
        }


class FredClient:
    """Small FRED API client for series discovery and observations."""

    def __init__(self, api_key: str | None = None, timeout: float = 15.0):
        self.api_key = api_key or os.environ.get("FRED_API_KEY")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("FRED_API_KEY is required.")

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        response = requests.get(
            f"{FRED_BASE_URL}/{path}",
            params={**params, "api_key": self.api_key, "file_type": "json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def search_series(self, query: str, limit: int = 5) -> list[FredSeries]:
        payload = self._get(
            "series/search",
            {
                "search_text": query,
                "limit": limit,
                "order_by": "popularity",
                "sort_order": "desc",
            },
        )
        return [
            FredSeries(
                id=item["id"],
                title=item.get("title", item["id"]),
                frequency=item.get("frequency", ""),
                units=item.get("units", ""),
                seasonal_adjustment=item.get("seasonal_adjustment", ""),
                popularity=int(item.get("popularity") or 0),
                notes=item.get("notes", ""),
            )
            for item in payload.get("seriess", [])
        ]

    def observations(
        self,
        series_id: str,
        *,
        observation_start: str | None = None,
        observation_end: str | None = None,
        limit: int = 120,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "series_id": series_id,
            "sort_order": "desc",
            "limit": limit,
        }
        if observation_start:
            params["observation_start"] = observation_start
        if observation_end:
            params["observation_end"] = observation_end

        payload = self._get("series/observations", params)
        rows = payload.get("observations", [])
        frame = pd.DataFrame(rows)
        if frame.empty:
            return pd.DataFrame(columns=["date", "value"])

        frame = frame[["date", "value"]].copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame["value"] = pd.to_numeric(frame["value"].replace(".", pd.NA), errors="coerce")
        return frame.dropna().sort_values("date").reset_index(drop=True)


class MacroSpecialist:
    """Retrieves macroeconomic series from FRED and summarizes them with OpenAI."""

    def __init__(
        self,
        *,
        fred_client: FredClient | None = None,
        openai_client: OpenAI | None = None,
        model: str = DEFAULT_MODEL,
    ):
        self.fred = fred_client or FredClient()
        self.openai = openai_client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.planner_chain = self._build_planner_chain()
        self.answer_chain = self._build_answer_chain()

    def ask(self, question: str) -> SpecialistResponse:
        plan = self._build_search_plan(question)
        series = self._discover_series(plan)
        if not series:
            raise ValueError("No matching FRED series were found for this question.")

        selected = series[: min(3, len(series))]
        start_date = plan.get("observation_start")
        end_date = plan.get("observation_end")
        observations = {
            item.id: self.fred.observations(
                item.id,
                observation_start=start_date,
                observation_end=end_date,
                limit=5000 if start_date or end_date else 120,
            )
            for item in selected
        }

        chart_path = self._maybe_plot(question, selected, observations, needs_chart=bool(plan.get("needs_chart")))
        answer = self._write_answer(question, selected, observations, chart_path)
        sources = [f"FRED series {item.id}: {item.title}" for item in selected]
        chart_url = f"/charts/{Path(chart_path).name}" if chart_path else None
        return SpecialistResponse(
            answer=answer,
            series=selected,
            sources=sources,
            chart_path=chart_path,
            chart_url=chart_url,
        )

    def _build_planner_chain(self):
        prompt = PromptTemplate.from_template(
            """You turn user macroeconomics questions into concise FRED search queries.

Return only JSON with:
- search_queries: 2 to 4 short strings likely to find FRED series.
- needs_chart: true if the user asks to plot, chart, compare over time, or analyze a historical pattern.
- observation_start: YYYY-MM-DD if the question asks for a date range or lookback window, otherwise null.
- observation_end: YYYY-MM-DD if the question names an end date, otherwise null.

Today: {today}
Question: {question}
"""
        )
        return prompt | RunnableLambda(self._call_openai) | StrOutputParser()

    def _build_answer_chain(self):
        prompt = PromptTemplate.from_template(
            """You are a macroeconomics analyst. Answer using only the supplied FRED data.

Be concise, cite FRED series ids by name, and say when data is missing or not enough for a strong conclusion.
Use the latest observations field for current-value questions, and include the exact latest numeric value from that field.
Mention that a chart is shown below only when chart_available is true. Do not print file paths or URLs.

Question:
{question}

Series metadata:
{series_metadata}

Recent observations:
{observations}

Latest observations:
{latest_observations}

Chart available:
{chart_available}
"""
        )
        return prompt | RunnableLambda(self._call_openai) | StrOutputParser()

    def _call_openai(self, prompt: str | PromptValue | BaseMessage) -> str:
        if isinstance(prompt, PromptValue):
            prompt_text = prompt.to_string()
        elif isinstance(prompt, BaseMessage):
            prompt_text = str(prompt.content)
        else:
            prompt_text = str(prompt)

        response = self.openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    def _build_search_plan(self, question: str) -> dict[str, Any]:
        fallback = self._fallback_queries(question)
        try:
            raw = self.planner_chain.invoke({"question": question, "today": date.today().isoformat()})
            parsed = self._normalize_plan(self._parse_json(raw))
            queries = parsed.get("search_queries") or fallback
            needs_chart = parsed.get("needs_chart")
            return {
                "search_queries": self._normalize_queries(queries, fallback),
                "needs_chart": needs_chart if isinstance(needs_chart, bool) else False,
                "observation_start": self._normalize_date(parsed.get("observation_start")),
                "observation_end": self._normalize_date(parsed.get("observation_end")),
            }
        except Exception:
            return {
                "search_queries": fallback,
                "needs_chart": False,
                "observation_start": None,
                "observation_end": None,
            }

    def _discover_series(self, plan: dict[str, Any]) -> list[FredSeries]:
        results: dict[str, tuple[int, FredSeries]] = {}
        for query in plan["search_queries"]:
            query_tokens = self._query_tokens(query)
            for series in self.fred.search_series(query, limit=5):
                score = self._series_relevance_score(series, query_tokens)
                previous = results.get(series.id)
                if previous is None or score > previous[0]:
                    results[series.id] = (score, series)
            if len(results) >= 8:
                break
        return [
            series
            for _, series in sorted(
                results.values(),
                key=lambda item: (item[0], item[1].popularity),
                reverse=True,
            )
        ]

    @staticmethod
    def _query_tokens(query: str) -> set[str]:
        stopwords = {"the", "and", "for", "with", "over", "past", "last", "rate", "rates", "usa", "u", "s"}
        return {
            token
            for token in re.findall(r"[a-z0-9]+", query.lower())
            if len(token) > 2 and token not in stopwords
        }

    @staticmethod
    def _series_relevance_score(series: FredSeries, query_tokens: set[str]) -> int:
        haystack = f"{series.id} {series.title}".lower()
        token_score = sum(1 for token in query_tokens if token in haystack)
        exact_title_bonus = 3 if " ".join(sorted(query_tokens)) and all(token in haystack for token in query_tokens) else 0
        return (token_score + exact_title_bonus) * 100 + series.popularity

    def _write_answer(
        self,
        question: str,
        series: list[FredSeries],
        observations: dict[str, pd.DataFrame],
        chart_path: str | None,
    ) -> str:
        metadata = [
            {
                "id": item.id,
                "title": item.title,
                "frequency": item.frequency,
                "units": item.units,
                "seasonal_adjustment": item.seasonal_adjustment,
            }
            for item in series
        ]
        recent = {
            series_id: frame.tail(12).assign(date=lambda df: df["date"].dt.strftime("%Y-%m-%d")).to_dict("records")
            for series_id, frame in observations.items()
        }
        latest = {
            series_id: self._latest_observation(frame)
            for series_id, frame in observations.items()
        }
        return self.answer_chain.invoke(
            {
                "question": question,
                "series_metadata": json.dumps(metadata, indent=2),
                "observations": json.dumps(recent, indent=2),
                "latest_observations": json.dumps(latest, indent=2),
                "chart_available": bool(chart_path),
            }
        )

    @staticmethod
    def _latest_observation(frame: pd.DataFrame) -> dict[str, Any] | None:
        if frame.empty:
            return None

        row = frame.iloc[-1]
        return {
            "date": row["date"].strftime("%Y-%m-%d"),
            "value": float(row["value"]),
        }

    def _maybe_plot(
        self,
        question: str,
        series: list[FredSeries],
        observations: dict[str, pd.DataFrame],
        *,
        needs_chart: bool,
    ) -> str | None:
        if not needs_chart:
            return None

        usable = [(item, observations[item.id]) for item in series if not observations[item.id].empty]
        if not usable:
            return None

        fig, ax = plt.subplots(figsize=(9, 5))
        for item, frame in usable:
            ax.plot(frame["date"], frame["value"], label=item.id)

        ax.set_title(question)
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()

        with NamedTemporaryFile(prefix="macro-specialist-", suffix=".png", delete=False) as output:
            fig.savefig(output.name, dpi=150)
        plt.close(fig)
        return output.name

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found.")
        return json.loads(match.group(0))

    @staticmethod
    def _normalize_plan(plan: dict[str, Any]) -> dict[str, Any]:
        return {str(key).strip(): value for key, value in plan.items()}

    @staticmethod
    def _normalize_queries(values: Iterable[Any], fallback: list[str]) -> list[str]:
        queries = [str(value).strip() for value in values if str(value).strip()]
        return queries[:4] or fallback

    @staticmethod
    def _normalize_date(value: Any) -> str | None:
        if value is None:
            return None

        candidate = str(value).strip()
        if not candidate or candidate.lower() in {"none", "null"}:
            return None

        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            return None

        return candidate

    @staticmethod
    def _fallback_queries(question: str) -> list[str]:
        lowered = question.lower()
        aliases = [
            ("gdp", "gross domestic product"),
            ("unemployment", "unemployment rate"),
            ("inflation", "consumer price index inflation"),
            ("interest rate", "federal funds rate"),
            ("fed", "federal funds rate"),
            ("exchange rate", "trade weighted dollar exchange rate"),
        ]
        queries = [query for token, query in aliases if token in lowered]
        if queries:
            return queries[:4]

        cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", question)
        words = [word for word in cleaned.split() if len(word) > 2]
        return [" ".join(words[:8]) or question]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Macro Specialist a question.")
    parser.add_argument("question", nargs="+", help="Question to answer")
    parser.add_argument("--json", action="store_true", help="Print the full response as JSON")
    args = parser.parse_args()

    specialist = MacroSpecialist()
    response = specialist.ask(" ".join(args.question))
    if args.json:
        print(json.dumps(response.to_dict(), indent=2))
    else:
        print(response.answer)
        if response.chart_path:
            print(f"\nChart: {response.chart_path}")


if __name__ == "__main__":
    main()
