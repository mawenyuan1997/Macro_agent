# Macro Specialist Writeup

## Architecture

The backend is centered on `MacroSpecialist`. It has three jobs:

1. Turn a user question into FRED search queries.
2. Retrieve the most relevant FRED series and recent observations.
3. Ask OpenAI to write a short answer grounded in those observations.

The first and third steps use LangChain prompt pipelines. I used `PromptTemplate`, `RunnableLambda`, and `StrOutputParser` from `langchain_core`. The actual OpenAI request is made through the official OpenAI client because this repo includes `langchain`, but not the newer `langchain-openai` package that provides `ChatOpenAI`.

FRED access is isolated in `FredClient`. It exposes two operations: `search_series` and `observations`. Keeping FRED behind a small client makes the orchestration easier to test and makes future data providers easier to add.

The system returns a `SpecialistResponse` dataclass with the final answer, selected series metadata, source labels, and an optional chart path. Plot requests generate a PNG with Matplotlib. Non-plot questions skip chart generation.

## Query Flow

For a question like "Plot US unemployment rate over the past 20 years":

1. The planner chain asks OpenAI for short FRED search queries and whether the question needs a chart.
2. If the planner fails, deterministic fallback query rules cover common macro terms such as GDP, unemployment, inflation, and federal funds.
3. `FredClient.search_series` queries FRED and ranks by FRED popularity.
4. The specialist fetches observations for the top series. If the question says "past N years" or "last N years", it sets an observation start date.
5. For chart questions, it plots the retrieved data.
6. The answer chain receives only the question, series metadata, recent observations, and chart path. It is instructed to stay grounded in that data and cite FRED series IDs.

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

The next provider should implement the same basic shape as `FredClient`: search metadata, retrieve observations or documents, and return normalized records. For example:

- World Bank: country-aware indicator search plus annual observations
- IMF: dataset and indicator search with country/frequency dimensions
- SEC filings: document search plus citation spans instead of time-series observations
- Proprietary data: authenticated search/retrieval with provider-specific permissions

Once there is more than one provider, I would add a small registry:

```python
providers = [FredProvider(), WorldBankProvider(), SecFilingProvider()]
```

The planner would choose provider intents, and the answer step would receive normalized evidence objects. That keeps the analyst logic from becoming a pile of provider-specific branches.

## Handling More Complex Questions

The current implementation can retrieve a few relevant series and summarize recent observations. More complex analysis needs a stronger intermediate representation.

Examples:

- "Compare GDP growth rates between the US and Eurozone" needs explicit country/region extraction and transformation into growth rates.
- "Is there a lag between Fed funds and unemployment?" needs aligned time series, lag calculation, and a statistical summary.
- "What happens to the dollar when the Fed raises rates?" needs event detection around rate hikes and a currency index series.

I would add an analysis layer between retrieval and answer writing. It would include transformations such as percent change, year-over-year growth, rolling averages, correlation, lag search, and event windows. The model should decide which analysis to run, but deterministic Python should do the math.

## Testing

I added one smoke test that uses the real `OPENAI_API_KEY` to verify that the LangChain/OpenAI planning path works. It intentionally does not try to fully validate FRED or the model's final prose.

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

The current version is a working take-home implementation: simple, inspectable, and designed so the main seams are in the right places.

## Tradeoffs

I optimized for a small amount of code that can run end to end. The biggest tradeoff is that series selection is not perfect. It uses OpenAI-generated search queries plus FRED popularity, which is reasonable for common questions but not enough for precise international or transformed indicators.

I also kept the web API minimal. That avoids dependency churn and keeps the submission focused on the backend design, but a real service should use FastAPI or another standard framework.
