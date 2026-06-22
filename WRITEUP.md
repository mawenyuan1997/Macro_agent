# Macro Specialist Writeup

## Architecture

The backend is centered on `MacroSpecialist`. It has three jobs:

1. Turn a user question into source-specific data requests.
2. Ask configured data-source clients to retrieve normalized evidence.
3. Ask OpenAI to write a short answer grounded in that evidence.

The first and third steps use LangChain prompt pipelines. I used `PromptTemplate`, `RunnableLambda`, and `StrOutputParser` from `langchain_core`. The actual OpenAI request is made through the official OpenAI client.

Data retrieval is organized around `DataSourceClient`, an abstract parent class that owns the common source-client flow: consume planner requests, apply date ranges, fetch source-specific candidates, fetch observations, and return a normalized `DataSourceResult`. `FredClient` is the first concrete implementation, but `MacroSpecialist` depends on the parent client interface rather than on FRED directly.

The system returns a `SpecialistResponse` dataclass with the final answer, normalized series metadata, source labels, and optional chart fields. Plot requests generate a PNG with Matplotlib and expose it through the local HTTP API.

## Query Flow

For a question like "Plot US unemployment rate over the past 20 years":

1. The planner chain asks OpenAI for `data_requests`, chart intent, and date ranges.
2. Each `DataSourceClient` receives only the requests addressed to its `source`.
3. `FredClient` supports FRED-specific request formats such as `series_id` and `series_search`.
4. Date constraints such as `observation_start` and `observation_end` live inside each request's `params`, with top-level fields kept as a fallback.
5. The specialist retrieves all unique candidate series returned by the source clients rather than computing a relevance ranking.
6. For chart questions, it plots the retrieved time series.
7. The answer chain receives the question, normalized metadata, recent observations, latest observations, and whether a chart is available. It is instructed to stay grounded in that data.

This is intentionally simple. The important boundary is that discovery and retrieval are separate from answer writing.

## Interface

The backend supports both a CLI and a small HTTP API.

The CLI is useful for quick evaluation:

```bash
python -m submission.macro_specialist "What is the current GDP of the US?"
```

The API is a minimal stdlib server with:

- `GET /health`
- `POST /chat`

I avoided adding FastAPI or Flask because the assignment does not require a production web layer, and the repo did not already include those dependencies. The API shape is still easy to move to FastAPI later.

## Extensibility

The next provider should subclass `DataSourceClient` and implement source-specific `search` and `observations` behavior. For example:

- World Bank: country-aware indicator search plus annual observations
- IMF: dataset and indicator search with country/frequency dimensions
- SEC filings: document search plus citation spans instead of time-series observations
- Proprietary data: authenticated search/retrieval with provider-specific permissions

The specialist already accepts multiple clients:

```python
specialist = MacroSpecialist(
    data_source_clients=[
        FredClient(),
        WorldBankClient(),
        IMFClient(),
    ]
)
```

The planner chooses request objects like `{source, query_type, query, params}`. Each client interprets its own `query_type`, which keeps source-specific formats out of `MacroSpecialist`.

## Handling More Complex Questions

The current implementation can retrieve a few relevant series and summarize recent observations. More complex analysis needs a stronger intermediate representation.

Examples:

- "Compare GDP growth rates between the US and Eurozone" needs explicit country/region extraction and transformation into growth rates.
- "Is there a lag between Fed funds and unemployment?" needs aligned time series, lag calculation, and a statistical summary.
- "What happens to the dollar when the Fed raises rates?" needs event detection around rate hikes and a currency index series.

I would add an analysis layer between retrieval and answer writing. It would include transformations such as percent change, year-over-year growth, rolling averages, correlation, lag search, and event windows. The model should decide which analysis to run, but deterministic Python should do the math.

## Testing

I added smoke tests that use real keys. One checks the LangChain/OpenAI planning path. Another calls `MacroSpecialist.ask()` for current real GDP, retrieves the latest `GDPC1` value from FRED, and verifies the answer contains that value.

For a production system I would add:

- Unit tests for FRED response parsing with mocked API payloads
- Tests for fallback query generation
- Tests for date-window parsing
- Golden tests for chart generation
- Integration tests with recorded FRED fixtures

## Production Readiness

The main missing production pieces are:

- Request timeouts and retry/backoff around both FRED and OpenAI
- Structured logging with request IDs
- Response caching for FRED series metadata and observations
- Better source citations with observation dates and FRED URLs
- Authentication and rate limiting for the HTTP API
- A proper ASGI server if the frontend is deployed
- Model-output validation for the planner JSON

The current version is a working take-home implementation: simple, inspectable, and designed so the main source-client boundary is in the right place.

## Tradeoffs

I optimized for a small amount of code that can run end to end. The biggest tradeoff is that the system now passes through all unique candidates returned by a source request. That keeps the retrieval layer simple and transparent, but it can give the answer writer extra context that may be irrelevant. A production version should add a separate evidence-selection step, preferably model-assisted and testable, instead of hard-coded ranking.

I also kept the web API minimal. That avoids dependency churn and keeps the submission focused on the backend design, but a real service should use FastAPI or another standard framework.
