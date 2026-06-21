# AI Macro Specialist

This project implements a small macroeconomic analyst that discovers FRED series, retrieves observations, and uses OpenAI through a LangChain prompt pipeline to answer user questions.

The backend is the core submission. The frontend is a simple Vite chat UI that can post to the backend `/chat` endpoint.

## Setup

Create a `.env` file at the repository root:

```bash
OPENAI_API_KEY=...
FRED_API_KEY=...
```

Install backend dependencies:

```bash
cd backend
poetry install
```

If you do not use Poetry, create a Python 3.12 virtualenv in `backend/.venv` and install the runtime dependencies there:

```bash
cd backend
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  openai==1.44.0 \
  httpx==0.27.2 \
  python-dotenv==1.0.1 \
  langchain==0.2.16 \
  pandas==2.2.3 \
  matplotlib==3.9.2 \
  requests==2.32.3
```

Install frontend dependencies:

```bash
cd frontend
pnpm install
```

## Run The Backend

From the `backend` directory:

```bash
poetry run python -m submission.macro_specialist "What is the current GDP of the US?"
```

For JSON output:

```bash
poetry run python -m submission.macro_specialist --json "Plot US unemployment rate over the past 20 years."
```

To run the HTTP API used by the frontend:

```bash
poetry run python -m submission.server --port 8000
```

The API exposes:

```text
GET  /health
POST /chat
```

`POST /chat` accepts:

```json
{ "question": "What is the current interest rate set by the Federal Reserve?" }
```

and returns:

```json
{
  "answer": "...",
  "series": [],
  "sources": [],
  "chart_path": null,
  "chart_url": null
}
```

## Run The Frontend

Start the API first, then:

```bash
cd frontend
pnpm run dev
```

In development, Vite proxies `/chat` to `http://127.0.0.1:8000/chat`. To point the UI at another backend:

```bash
VITE_CHAT_API_URL=http://localhost:8000/chat pnpm run dev
```

## Tests

There is one smoke test that uses the real OpenAI key to verify the LangChain/OpenAI planning path:

```bash
cd backend
poetry run python -m unittest tests.test_openai_smoke
```

Or, if you used the uv virtualenv:

```bash
cd backend
.venv/bin/python -m unittest tests.test_openai_smoke
```

It skips if `OPENAI_API_KEY` is missing.

## MacroSpecialist API

Main class: `submission.macro_specialist.MacroSpecialist`

```python
from submission.macro_specialist import MacroSpecialist

specialist = MacroSpecialist()
response = specialist.ask("Compare GDP growth rates between the US and the Eurozone over the last decade.")

print(response.answer)
print(response.sources)
print(response.chart_path)
```

`MacroSpecialist.ask(question: str) -> SpecialistResponse`

The response contains:

- `answer`: concise model-written answer grounded in FRED observations
- `series`: selected FRED series metadata
- `sources`: readable FRED source labels
- `chart_path`: generated PNG path for plot/chart questions, otherwise `None`

Supporting class: `FredClient`

- `search_series(query, limit=5)` searches FRED series by text.
- `observations(series_id, observation_start=None, limit=120)` returns a cleaned Pandas dataframe of dates and numeric values.

## Notes

The implementation uses LangChain for prompt composition and runnable chains, but keeps the OpenAI call direct through the official OpenAI client because the provided dependency set includes `langchain`, not `langchain-openai`.
