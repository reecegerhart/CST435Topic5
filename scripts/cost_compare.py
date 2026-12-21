"""Frontier-LLM vs TrioFormer cost per 1,000 requests.

You supply the prices (look up the CURRENT published rates and note the date in
the README -- they change). Example:

    python scripts/cost_compare.py --frontier-in-per-mtok 3 --frontier-out-per-mtok 15 \\
        --tokens-in 200 --tokens-out 50 --render-monthly-usd 7 --requests-per-month 100000
"""
import argparse

p = argparse.ArgumentParser()
p.add_argument("--frontier-in-per-mtok", type=float, required=True, help="USD per 1M input tokens")
p.add_argument("--frontier-out-per-mtok", type=float, required=True, help="USD per 1M output tokens")
p.add_argument("--tokens-in", type=int, required=True, help="input tokens per request")
p.add_argument("--tokens-out", type=int, required=True, help="output tokens per request")
p.add_argument("--render-monthly-usd", type=float, required=True, help="your instance's monthly price (0 for free tier)")
p.add_argument("--requests-per-month", type=int, required=True)
a = p.parse_args()

frontier_per_req = (a.tokens_in * a.frontier_in_per_mtok + a.tokens_out * a.frontier_out_per_mtok) / 1e6
own_per_req = a.render_monthly_usd / a.requests_per_month
print(f"Frontier LLM : ${frontier_per_req * 1000:.4f} per 1,000 requests (scales linearly)")
print(f"TrioFormer   : ${own_per_req * 1000:.4f} per 1,000 requests at {a.requests_per_month:,}/month (fixed monthly cost)")
if frontier_per_req > 0 and a.render_monthly_usd > 0:
    print(f"Break-even   : {a.render_monthly_usd / frontier_per_req:,.0f} requests/month")
print("Remember: the tiny models only do their one toy task; the frontier model does open-ended work.")
