# Deploying the three tiers

1. **Supabase** — create a project. SQL Editor → paste `db/migrations/001_init.sql` → Run.
   Settings → API: copy the project URL, the **anon** key, and the **service_role** key.
2. **Train and commit weights** — `python scripts/train_all.py`, then commit `artifacts/*.pt`
   (so Render loads them instead of training at startup). Optionally run
   `python scripts/benchmark_vs_torch.py` and paste the table in the README.
3. **Render** — New → Blueprint → select the repo (`render.yaml`). Set secrets `SUPABASE_URL`,
   `SUPABASE_SERVICE_KEY`, `INPUT_HASH_SALT`. Wait for `/healthz` to report `"status":"ok"`.
4. **Streamlit Community Cloud** — main file `ui/app.py`; Secrets: `API_URL`, `SUPABASE_URL`,
   `SUPABASE_ANON_KEY` (anon only).
5. **Measure for the reflection** — let the Render service idle ~15 min, then use the app once and record:
   the cold-start wait (sidebar), a warm server-side latency and end-to-end time for each model.
6. Fill in URLs in `README.md` and `ui/README.md`; record the walkthrough videos.
