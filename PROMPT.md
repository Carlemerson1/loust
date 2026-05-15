# PROMPT.md — Current Session Context

## Current Focus

Building the data pipeline from scratch. Goal is to validate the full
ingest -> clean -> normalize flow using Massive (Polygon) WebSocket API
before any model development begins.

## Immediate Next Steps

1. Implement data/ingest.py — Massive WebSocket connection, second/minute
   bar streaming, reconnection logic, bar buffering
2. Implement data/clean.py — outlier removal, gap filling, halt detection
3. Implement data/normalize.py — cross-sectional z-scoring
4. Implement data/universe.py — ticker loading, liquidity filtering
5. Smoke test the full pipeline end to end with a small universe

## What is Not Started Yet

Everything below data/ is empty scaffolding. Do not touch features/, model/,
signal/, execution/, backtest/, or analysis/ until the pipeline is validated.

## Key Reminders

- Massive Starter plan: unlimited calls, 15-min delayed data, second aggregates, WebSockets
- Execution will be via Alpaca paper trading — not yet wired up
- No model training until pipeline is confirmed working
- Use a small universe (5-10 tickers) for smoke testing
- config/.env holds API keys — never touch or print contents

## Code Style
- Write comprehensive docstrings for every function: purpose, args, returns, raises
- Comment non-obvious logic inline — especially anything involving the WebSocket
  message format, timestamp handling, or bar buffering
- Prefer clarity over brevity in comments; this codebase will be extended over time