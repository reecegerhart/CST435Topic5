# Deployment Reflection (TrioDeck) — draft

> Replace every **[MEASURE]** with your real numbers from `docs/DEPLOY.md` step 5. Do not estimate. Rewrite in your own words.

## 1. Measurement
- Cold start: after ~15 minutes idle, the first request took **[MEASURE] s** before the service answered.
- Warm, per model (server-side `latency_ms` vs end-to-end in the UI):
  | Model | Server-side (ms) | End-to-end (ms) | Gap (ms) |
  |---|---|---|---|
  | Encoder | [MEASURE] | [MEASURE] | [MEASURE] |
  | Decoder | [MEASURE] | [MEASURE] | [MEASURE] |
  | Encoder–Decoder | [MEASURE] | [MEASURE] | [MEASURE] |

**Why the gap exists (it is not the model).** The server-side figure times only the forward pass inside
the service. The end-to-end figure also includes network transit between Streamlit's servers and Render
(twice), TLS and request parsing, JSON serialization of the attention matrices, **queueing** if the single
free-tier worker is busy, and the Supabase logging write that happens before the response. A **cold start**
is a separate, much larger delay: the free instance was asleep and had to boot Python, import torch, and load
three weight files before it could answer at all. The model did not get slower; the platform had to wake up.

## 2. Architecture: one cost, one benefit
- **Benefit:** separation of duties. The UI tier holds only an anon key and cannot run models or write to the
  database, so a leak there exposes far less; the heavy dependency (torch) lives in one place; each tier
  deploys and fails independently — the UI stayed usable and said so when the service was asleep.
- **Cost:** every action crosses two network hops, so my measured end-to-end time was **[MEASURE]×** the
  server-side time, and the free tier's cold start (**[MEASURE] s**) is a user-visible penalty a single
  local app would never have.

## 3. Christian-worldview reflection: honest measurement
The easiest number to hide was the **cold-start delay of [MEASURE] s**. I could have warmed the service
before a demo, or shown only the server-side `latency_ms` of **[MEASURE] ms**, and the app would have looked
about [MEASURE]× faster than a real first-time visitor experiences it. I chose to display the delay, the
end-to-end time, and the gap, each labeled. Scripture treats the measuring instrument itself as a moral
matter: "A false balance is an abomination to the LORD, but a just weight is his delight" (Proverbs 11:1; see
also 20:23). A latency figure is a weight placed on the scale for a user; choosing the flattering one is a
false balance even if every digit is technically true. "Having put away falsehood, let each one of you speak
the truth with his neighbor" (Ephesians 4:25) — the neighbor here is whoever relies on my numbers to decide
whether this architecture is worth its cost. Showing the number that makes my work look worse is a small
act of being "faithful in a very little" (Luke 16:10), and it is also what makes my architecture argument
credible: I can only claim the benefits of tiering honestly if I also report its costs.
