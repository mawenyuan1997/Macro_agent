from __future__ import annotations

import argparse
import json
import os
import re
from abc import ABC, abstractmethod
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
class MacroSeries:
    source: str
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
    series: list[MacroSeries]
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


@dataclass(frozen=True)
class DataSourceResult:
    source_name: str
    series: list[MacroSeries]
    observations: dict[str, pd.DataFrame]
    sources: list[str]


@dataclass(frozen=True)
class DataRequest:
    source: str
    query_type: str
    query: str
    params: dict[str, Any]


class DataSourceClient(ABC):
    name: str
    default_query_type = "search"

    def retrieve(self, plan: dict[str, Any]) -> DataSourceResult:
        """Return data relevant to the planner output."""
        series_by_key: dict[str, MacroSeries] = {}
        date_ranges: dict[str, tuple[str | None, str | None]] = {}

        for request in self._requests_for_plan(plan):
            observation_start, observation_end = self._date_range_for_request(request, plan)
            for series in self.search(request):
                key = self.observation_key(series)
                if key not in series_by_key:
                    series_by_key[key] = series
                    date_ranges[key] = (observation_start, observation_end)

        series = list(series_by_key.values())
        observations = {
            self.observation_key(item): self.observations(
                item.id,
                observation_start=date_ranges[self.observation_key(item)][0],
                observation_end=date_ranges[self.observation_key(item)][1],
                limit=5000
                if date_ranges[self.observation_key(item)][0] or date_ranges[self.observation_key(item)][1]
                else 120,
            )
            for item in series
        }
        return DataSourceResult(
            source_name=self.name,
            series=series,
            observations=observations,
            sources=[self.source_label(item) for item in series],
        )

    @staticmethod
    def observation_key(series: MacroSeries) -> str:
        return f"{series.source}:{series.id}"

    def _requests_for_plan(self, plan: dict[str, Any]) -> list[DataRequest]:
        requests_for_source = [
            request
            for request in plan.get("data_requests", [])
            if request.source == self.name
        ]
        if requests_for_source:
            return requests_for_source

        return [
            DataRequest(
                source=self.name,
                query_type=self.default_query_type,
                query=query,
                params={
                    "observation_start": plan.get("observation_start"),
                    "observation_end": plan.get("observation_end"),
                },
            )
            for query in plan.get("search_queries", [])
        ]

    @staticmethod
    def _date_range_for_request(
        request: DataRequest,
        plan: dict[str, Any],
    ) -> tuple[str | None, str | None]:
        return (
            request.params.get("observation_start") or plan.get("observation_start"),
            request.params.get("observation_end") or plan.get("observation_end"),
        )

    @abstractmethod
    def search(self, request: DataRequest) -> list[MacroSeries]:
        """Return candidate series/documents for a source-specific request."""

    @abstractmethod
    def observations(
        self,
        series_id: str,
        *,
        observation_start: str | None = None,
        observation_end: str | None = None,
        limit: int = 120,
    ) -> pd.DataFrame:
        """Return normalized dated observations for a source item."""

    def source_label(self, series: MacroSeries) -> str:
        return f"{series.source.upper()} series {series.id}: {series.title}"


class FredClient(DataSourceClient):
    """Small FRED API client for series discovery and observations."""

    name = "fred"
    default_query_type = "series_search"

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

    def search(self, request: DataRequest) -> list[MacroSeries]:
        if request.query_type == "series_id":
            return [self.series(request.query)]
        if request.query_type in {"series_search", "search"}:
            return self.search_series(request.query, limit=int(request.params.get("limit") or 5))
        return []

    def series(self, series_id: str) -> MacroSeries:
        payload = self._get("series", {"series_id": series_id})
        rows = payload.get("seriess", [])
        if not rows:
            raise ValueError(f"FRED series not found: {series_id}")
        return self._to_series(rows[0])

    def search_series(self, query: str, limit: int = 5) -> list[MacroSeries]:
        payload = self._get(
            "series/search",
            {
                "search_text": query,
                "limit": limit,
                "order_by": "popularity",
                "sort_order": "desc",
            },
        )
        return [self._to_series(item) for item in payload.get("seriess", [])]

    @staticmethod
    def _to_series(item: dict[str, Any]) -> MacroSeries:
        return MacroSeries(
            source="fred",
            id=item["id"],
            title=item.get("title", item["id"]),
            frequency=item.get("frequency", ""),
            units=item.get("units", ""),
            seasonal_adjustment=item.get("seasonal_adjustment", ""),
            popularity=int(item.get("popularity") or 0),
            notes=item.get("notes", ""),
        )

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
    """Retrieves macroeconomic data from configured sources and summarizes it with OpenAI."""

    def __init__(
        self,
        *,
        data_source_clients: list[DataSourceClient] | None = None,
        openai_client: OpenAI | None = None,
        model: str = DEFAULT_MODEL,
    ):
        self.data_source_clients = data_source_clients if data_source_clients is not None else [FredClient()]
        self.openai = openai_client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.planner_chain = self._build_planner_chain()
        self.answer_chain = self._build_answer_chain()

    def ask(self, question: str) -> SpecialistResponse:
        plan = self._build_search_plan(question)
        evidence = self._retrieve_evidence(plan)
        series = evidence.series
        if not series:
            raise ValueError("No matching macroeconomic data was found for this question.")

        chart_path = self._maybe_plot(question, series, evidence.observations, needs_chart=bool(plan.get("needs_chart")))
        answer = self._write_answer(question, series, evidence.observations, chart_path)
        chart_url = f"/charts/{Path(chart_path).name}" if chart_path else None
        return SpecialistResponse(
            answer=answer,
            series=series,
            sources=evidence.sources,
            chart_path=chart_path,
            chart_url=chart_url,
        )

    def _build_planner_chain(self):
        prompt = PromptTemplate.from_template(
            """You turn user macroeconomics questions into source-specific macro data requests.

Return only JSON with:
- data_requests: a list of source-specific requests. Each request has:
  - source: currently use "fred" for public macroeconomic time series.
  - query_type: for fred, use "series_id" when an exact FRED id is obvious, otherwise "series_search".
  - query: exact id for "series_id", or a concise search string for "series_search".
  - params: object containing source-specific params. Put observation_start and observation_end here when relevant.
- search_queries: optional legacy fallback list of concise search strings.
- needs_chart: true if the user asks to plot, chart, compare over time, or analyze a historical pattern.
- observation_start: YYYY-MM-DD if the question asks for a date range or lookback window, otherwise null.
- observation_end: YYYY-MM-DD if the question names an end date, otherwise null.

Examples:
- Current real GDP should use fred series_id GDPC1.
- Current nominal GDP should use fred series_id GDP.
- US unemployment rate should use fred series_id UNRATE.
- Federal funds rate should use fred series_id FEDFUNDS.

Today: {today}
Question: {question}
"""
        )
        return prompt | RunnableLambda(self._call_openai) | StrOutputParser()

    def _build_answer_chain(self):
        prompt = PromptTemplate.from_template(
            """You are a macroeconomics analyst. Answer using only the supplied data.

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
            observation_start = self._normalize_date(parsed.get("observation_start"))
            observation_end = self._normalize_date(parsed.get("observation_end"))
            return {
                "data_requests": self._normalize_data_requests(
                    parsed.get("data_requests"),
                    observation_start=observation_start,
                    observation_end=observation_end,
                ),
                "search_queries": self._normalize_queries(queries, fallback),
                "needs_chart": needs_chart if isinstance(needs_chart, bool) else False,
                "observation_start": observation_start,
                "observation_end": observation_end,
            }
        except Exception:
            return {
                "data_requests": self._fallback_data_requests(fallback),
                "search_queries": fallback,
                "needs_chart": False,
                "observation_start": None,
                "observation_end": None,
            }

    def _retrieve_evidence(self, plan: dict[str, Any]) -> DataSourceResult:
        all_series: list[MacroSeries] = []
        all_observations: dict[str, pd.DataFrame] = {}
        all_sources: list[str] = []

        for client in self.data_source_clients:
            result = client.retrieve(plan)
            all_series.extend(result.series)
            all_observations.update(result.observations)
            all_sources.extend(result.sources)

        return DataSourceResult(
            source_name="combined",
            series=all_series,
            observations=all_observations,
            sources=all_sources,
        )

    def _write_answer(
        self,
        question: str,
        series: list[MacroSeries],
        observations: dict[str, pd.DataFrame],
        chart_path: str | None,
    ) -> str:
        metadata = [
            {
                "id": item.id,
                "observation_key": DataSourceClient.observation_key(item),
                "source": item.source,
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
        series: list[MacroSeries],
        observations: dict[str, pd.DataFrame],
        *,
        needs_chart: bool,
    ) -> str | None:
        if not needs_chart:
            return None

        usable = [
            (item, observations[DataSourceClient.observation_key(item)])
            for item in series
            if DataSourceClient.observation_key(item) in observations
            and not observations[DataSourceClient.observation_key(item)].empty
        ]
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

    def _normalize_data_requests(
        self,
        values: Any,
        *,
        observation_start: str | None,
        observation_end: str | None,
    ) -> list[DataRequest]:
        if not isinstance(values, list):
            return []

        requests: list[DataRequest] = []
        for value in values:
            if not isinstance(value, dict):
                continue

            source = str(value.get("source") or "fred").strip().lower()
            query_type = str(value.get("query_type") or "series_search").strip()
            query = str(value.get("query") or "").strip()
            params = value.get("params") if isinstance(value.get("params"), dict) else {}

            if not query:
                continue

            normalized_params = dict(params)
            normalized_params["observation_start"] = (
                self._normalize_date(normalized_params.get("observation_start")) or observation_start
            )
            normalized_params["observation_end"] = (
                self._normalize_date(normalized_params.get("observation_end")) or observation_end
            )

            requests.append(
                DataRequest(
                    source=source,
                    query_type=query_type,
                    query=query,
                    params=normalized_params,
                )
            )

        return requests

    @staticmethod
    def _fallback_data_requests(queries: list[str]) -> list[DataRequest]:
        return [
            DataRequest(
                source="fred",
                query_type="series_search",
                query=query,
                params={"observation_start": None, "observation_end": None},
            )
            for query in queries
        ]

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
