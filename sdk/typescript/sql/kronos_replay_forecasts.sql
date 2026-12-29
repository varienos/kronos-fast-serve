-- Content-addressed cache table for deterministic Kronos forecast replay.
-- Keyed by SHA-256 of (symbol, barMs, lastBarOpenMs, horizon, model, paths,
-- lookback, temperature, topP, topK, seed, bar contents).
-- Live callers write asynchronously off the critical path; backtests read
-- from this table first to reproduce identical forecasts without calling the
-- inference server again.

create table if not exists kronos_replay_forecasts (
  cache_key text primary key check (cache_key ~ '^[0-9a-f]{64}$'),
  symbol text not null,
  bar_ms integer not null check (bar_ms > 0),
  last_bar_open_ms bigint not null check (last_bar_open_ms > 0),
  horizon integer not null check (horizon between 1 and 120),
  seed bigint not null check (seed >= 0),
  model text not null,
  paths integer not null check (paths between 1 and 100),
  forecast jsonb not null,
  created_at timestamptz not null default now()
);

create index if not exists kronos_replay_forecasts_symbol_bar_idx
  on kronos_replay_forecasts (symbol, last_bar_open_ms);

create index if not exists kronos_replay_forecasts_created_idx
  on kronos_replay_forecasts (created_at);
