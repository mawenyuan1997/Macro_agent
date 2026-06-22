# Macro Specialist Writeup

## Architecture

The backend is centered on `MacroSpecialist`. On the high level it does three steps:

1. Turn a user question into source-specific data requests.
2. Ask configured data-source clients to retrieve normalized evidence.
3. Ask OpenAI to write a short answer based on that evidence.

The first and third steps use LangChain prompt pipelines. I used `PromptTemplate`, `RunnableLambda`, and `StrOutputParser` from `langchain_core`. The actual OpenAI request is made through the official OpenAI client.

Data retrieval is implemented in `DataSourceClient`, an abstract parent class that owns the common source-client flow: consume planner requests, apply date ranges, fetch source-specific candidates, fetch observations, and return a normalized `DataSourceResult`. `FredClient` is the first concrete implementation. `MacroSpecialist` takes in a list of parent class, so it's straightforward to implement and support other data source clients.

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

## Extensibility

Each data source client is a `DataSourceClient` and implements source-specific `search` and `observations` behavior.

The specialist already accepts multiple clients as a list:

```python
specialist = MacroSpecialist(
    data_source_clients=[
        FredClient(),
        ...,
    ]
)
```

The planner chooses request objects like `{source, query_type, query, params}`. Each client interprets its own `query_type`, which keeps source-specific formats out of `MacroSpecialist`.

## Testing

I added smoke tests that use real keys. One checks the LangChain/OpenAI planning path. Another calls `MacroSpecialist.ask()` for current real GDP, retrieves the latest `GDPC1` value from FRED, and verifies the answer contains that value.

For a production system I would add:

- Unit tests for FRED response parsing with mocked API payloads
- Tests for fallback query generation
- Tests for date-window parsing

## Production Readiness

The main missing production pieces are:

- Request timeouts and retry/backoff around both FRED and OpenAI
- Response caching for FRED series metadata and observations
- Better source citations with observation dates and FRED URLs
- Authentication and rate limiting for the HTTP API



