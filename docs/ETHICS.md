# Ethical consideration — lowered bar, new responsibilities

## The lowered bar
A student with a laptop can now train a transformer, wrap it in an API, and put it on free hosting in an
afternoon. Open tutorials, free tiers and pretrained models removed the cost and gatekeeping that once
limited who could ship such a tool. That is good: more people can build useful things. It also means the
checks that expertise and cost used to provide no longer happen automatically.

## New responsibilities
- **Say what it is.** These are toy models on synthetic data. The UI and model card state that, flag wrong
  answers (a failed reversal is shown as a failure), and never present a heatmap as proof of correctness.
- **Measure honestly.** Report both server-side and end-to-end latency, including cold starts.
- **Collect less.** Decide up front what is recorded, and secure it (secrets managers, least-privilege keys).
- **Know the limits before pointing it at people.** A model trained on palindromes must not be repurposed
  for text about real people without data review, evaluation, and consent.

## What the `inferences` table records — and deliberately does not
**Records:** model name, a salted SHA-256 of the input, the model's output, server-side latency, timestamp.
**Does not record:** the raw input, the caller's IP address, any user identity or session, or attention
maps. The anon key used by the UI cannot read this table at all, only the aggregated `benchmarks` view.
*Caveat:* the input space here is tiny (5 symbols), so an unsalted hash could be reversed by trying every
input. That is why `INPUT_HASH_SALT` is a server-side secret. Hashing is pseudonymization, not anonymity.

## Christian-worldview reflection on stewardship (draft — revise in your own words)
Scripture frames capability as something entrusted, not owned: "it is required of stewards that they be
found faithful" (1 Corinthians 4:2), and "everyone to whom much was given, of him much will be required"
(Luke 12:48). A lowered bar means more of us are handed powerful tools with fewer guardrails, which raises
the weight of faithfulness rather than lowering it. Faithfulness here is concrete: tell the truth about what
the tool can do ("put away falsehood, let each one speak the truth with his neighbor," Ephesians 4:25),
protect the people whose data passes through it (Luke 16:10, faithful in little things), and choose not to
store what we do not need. Stewardship of the data layer means treating every row as belonging to someone,
even when the "someone" is hidden behind a hash. Where I deliberately record less, I am choosing care over convenience.
