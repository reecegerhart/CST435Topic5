-- 001_init.sql  --  TrioFormer data layer.
-- Supabase dashboard: SQL Editor -> New query -> paste -> Run.

-- One row per served model inference. We store a HASH of the input, never the
-- raw input, plus the model's output and the SERVER-SIDE latency.
create table if not exists inferences (
    id           bigint generated always as identity primary key,
    model        text             not null check (model in ('encoder','decoder','encdec')),
    input_sha256 text             not null,
    output       jsonb            not null,
    latency_ms   double precision not null,
    created_at   timestamptz      not null default now()
);
create index if not exists idx_inferences_model_created on inferences (model, created_at);

-- Median / p95 / mean latency per model per minute. The UI's Latency History
-- tab charts this view directly. (Change 'minute' to 'hour' for a long-lived deployment.)
drop materialized view if exists benchmarks;
create materialized view benchmarks as
select model,
       date_trunc('minute', created_at)                                as bucket,
       count(*)                                                        as n,
       percentile_cont(0.5)  within group (order by latency_ms)        as median_ms,
       percentile_cont(0.95) within group (order by latency_ms)        as p95_ms,
       avg(latency_ms)                                                 as mean_ms
from inferences
group by model, date_trunc('minute', created_at);

-- Materialized views do not refresh themselves. The API calls this on /benchmarks.
create or replace function refresh_benchmarks() returns void
language sql security definer as $$ refresh materialized view benchmarks $$;
revoke all on function refresh_benchmarks() from public, anon, authenticated;
grant execute on function refresh_benchmarks() to service_role;

-- Row Level Security: the anon key (UI tier) can read NOTHING in `inferences`,
-- and can only SELECT the aggregated `benchmarks` view (no inputs, no outputs).
alter table inferences enable row level security;
revoke all on benchmarks from anon, authenticated;
grant select on benchmarks to anon;
