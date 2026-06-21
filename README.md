# Mana Take-Home: AI Macro Specialist

## Overview

Build a backend system that implements an AI-powered Macroeconomics Specialist — part of a larger collection of financial analyst AIs. The specialist should answer questions about macroeconomic indicators by retrieving data from the [FRED API](https://fred.stlouisfed.org/docs/api/fred/), then use OpenAI for analysis and insight.

We care most about **thoughtfulness in design**, **elegance of the solution**, and **extensibility/maintainability**. This assignment tests how well you can build a base system that could grow into a production system. Your writeup is as important as your code. You can use AI to assist in writing code but please do not use AI for your writeup.

**Time guidance:** ~4 hours

## What We Provide

### LLM Wrappers (`mana/llms/`)

Two ready-to-use wrappers for OpenAI's API:

- **`OpenAI`** — standard chat completion wrapper (streaming, retries, token counting)
- **`InstructorOpenAI`** — structured output wrapper using [Instructor](https://github.com/jxnl/instructor), returns typed Pydantic models

See `backend/samples/` for usage examples of both. You do not need to use these, but they might be helpful.

### Sample Data (`backend/data/`)

We include SEC filings and natural rate estimates as reference data. **This data is not required for the assignment** — it's provided as inspiration for how the system might be extended to additional data sources in the future. You do not need to use it.

### API Keys

You have been provided API keys for OpenAI, Pinecone Serverless, and FRED. For Pinecone, create an index called `takehome-macro-firstname-lastname`. Note that you do not need to use Pinecone unless it is required in your architecture. 

## Requirements

### 1. MacroSpecialist Class

Design and implement a `MacroSpecialist` class that orchestrates data retrieval and analysis. This is the core of the assignment — focus on clean abstractions that would allow the system to grow.

### 2. FRED Data Integration

Integrate with the [FRED API](https://fred.stlouisfed.org/docs/api/fred/) to fetch economic data. The system should be able to query **any data series available on FRED**, not just a fixed set. The specialist should be able to discover and retrieve relevant series based on the user's question.

### 3. Interface

The backend should expose an interface for interaction. A **CLI is acceptable** as a minimum, but a basic chat frontend (React, Streamlit, or similar) is a bonus.

### 4. Testing

Write tests for the MacroSpecialist class and retrieval system. Focus on meaningful tests that validate core behavior.

## Sample Questions

The system should be able to handle questions like:

- What is the current GDP of the US?
- What is the unemployment rate in Japan?
- What is the current interest rate set by the Federal Reserve?
- Plot the GDP growth rate in the US over the past 10 years.
- Plot US unemployment rate over the past 20 years.

**Bonus**:

- How has the relationship between inflation and unemployment in the US changed over the past 30 years?
- Compare GDP growth rates between the US and the Eurozone over the last decade. Which economy showed more volatility?
- What tends to happen to the US dollar exchange rate when the Fed raises interest rates? Show the historical pattern.
- Is there a lag between changes in the federal funds rate and changes in the unemployment rate? If so, how long is it typically?

## What We're Looking For

**Architecture & Extensibility** — How well does the system support adding new data sources, new types of analysis, or more complex queries? Would another engineer be able to pick this up and extend it?

**Code Quality** — Clean, readable, well-organized code. Good abstractions that aren't over-engineered.

**Writeup** — This is critical. We want to understand your thinking:
- How does your architecture work, and why did you make the choices you did?
- How would the system be extended to support additional data sources (e.g., World Bank, IMF, proprietary datasets) and data types (e.g. SEC filings)?
- How would it handle more complex queries?
- What would need to change to make this production-ready?
- What tradeoffs did you make given the time constraint?

**Functionality** — Does the system work? Can it answer questions accurately and cite its sources?

**Testing** — Meaningful test coverage that validates core behavior, not just line coverage.

## Submission Guidelines

Submit a zip file containing:

1. Complete source code
2. A **README** with:
   - Setup instructions (including API key configuration and any data ingestion steps)
   - How to run the system and interact with it
   - API documentation for the MacroSpecialist class
3. A **writeup** (2–3 pages) covering the points described above — architecture decisions, extensibility plan, tradeoffs, and what you'd do with more time

Good luck! We look forward to seeing your approach.
