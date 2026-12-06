"""TrioDeck -- Streamlit interface tier (Streamlit Community Cloud).

Tier boundary: this app runs NO model and writes NO SQL. Every inference is an
HTTPS call to the TrioFormer service; the only database access is one
read-only SELECT on the aggregated `benchmarks` view using the public ANON key.

Secrets (st.secrets): API_URL, SUPABASE_URL, SUPABASE_ANON_KEY.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from api_client import ApiResult, call_api

st.set_page_config(page_title="TrioDeck", page_icon="🔺", layout="wide")


# ---------------------------------------------------------------------------
# configuration + shared helpers
# ---------------------------------------------------------------------------
def _secret(name: str):
    try:
        return st.secrets[name]
    except Exception:
        return None


API_URL, SB_URL, SB_ANON = _secret("API_URL"), _secret("SUPABASE_URL"), _secret("SUPABASE_ANON_KEY")
if not (API_URL and SB_URL and SB_ANON):
    st.error("Missing secrets. Set API_URL, SUPABASE_URL and SUPABASE_ANON_KEY in the Streamlit "
             "secrets manager (see ui/.streamlit/secrets.toml.example).")
    st.stop()


@st.cache_resource
def supabase_anon():
    from supabase import create_client
    return create_client(SB_URL, SB_ANON)


def parse_seq(raw: str):
    try:
        seq = [int(t) for t in raw.replace(" ", "").split(",") if t]
    except ValueError:
        st.error("Use comma-separated whole numbers, e.g. 2,4,5,3,3,5,4,2")
        return None
    if not (2 <= len(seq) <= 16) or any(t < 1 or t > 5 for t in seq):
        st.error("Enter 2 to 16 symbols, each from 1 to 5.")
        return None
    return seq


def request(method: str, path: str, payload: dict | None = None, label: str = "") -> ApiResult:
    """Call the service. Shows a cold-start notice while waiting, and a plain,
    actionable error on failure. Returns the ApiResult (check .ok)."""
    ph = st.empty()
    res = call_api(API_URL, method, path, payload,
                   on_wait=lambda s: ph.info(
                       f"⏳ Waiting for the service to respond ({s:.0f}s). If it was asleep, "
                       "this is a cold start and can take a minute."))
    ph.empty()
    if res.ok and res.cold_start_s > 0:
        st.session_state["last_cold_start_s"] = res.cold_start_s
    if not res.ok:
        (st.warning if res.kind == "cold_start" else st.error)(res.message)
    return res


def latency_panel(server_ms: float, res: ApiResult):
    """Two DIFFERENT numbers, labeled separately."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Server-side latency (latency_ms)", f"{server_ms:.1f} ms",
              help="Time the model's forward pass took inside the service. Excludes network, "
                   "request parsing, and the database write.")
    c2.metric("End-to-end (UI tier ⇄ service)", f"{res.e2e_ms:.0f} ms",
              help="Full round trip measured by this app: network transit both ways, queueing, "
                   "JSON handling, the Supabase logging write, plus the model.")
    c3.metric("Cold-start wait", f"{res.cold_start_s:.0f} s" if res.cold_start_s else "none",
              help="Extra time spent waiting for a sleeping service to wake up. Only on first call.")
    gap = max(res.e2e_ms - server_ms, 0)
    st.caption(f"The ~{gap:.0f} ms gap is not the model being slow: it is network transit, "
               "request queueing and serialization, and the logging write. "
               "(Measured from the UI server, not from your browser.)")


def heatmaps(attn, row_labels, col_labels, title, xlabel="attends to", ylabel="query position"):
    a = np.asarray(attn)                                     # [L, H, Tq, Tk]
    st.markdown(f"**{title}**")
    for layer in range(a.shape[0]):
        cols = st.columns(a.shape[1])
        for head in range(a.shape[1]):
            fig, ax = plt.subplots(figsize=(2.6, 2.6))
            ax.imshow(a[layer, head], cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(len(col_labels)))
            ax.set_yticks(range(len(row_labels)))
            ax.set_xticklabels(col_labels, fontsize=6)
            ax.set_yticklabels(row_labels, fontsize=6)
            ax.set_xlabel(xlabel, fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.set_title(f"layer {layer + 1}, head {head + 1}", fontsize=8)
            fig.tight_layout()
            cols[head].pyplot(fig)
            plt.close(fig)


def archetype_sidebar(title: str, body: str):
    st.info(f"**When to use this archetype: {title}**\n\n{body}")


def fresh(key: str):
    """Forget the previous result BEFORE a new call so a failed call never leaves
    an old result on screen looking live."""
    st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# header + service status
# ---------------------------------------------------------------------------
st.title("🔺 TrioDeck — three Transformers, side by side")
st.caption("Streamlit (this UI) → FastAPI on Render (the models) → Supabase (logs + benchmarks)")

with st.sidebar:
    st.subheader("Service status")
    if st.button("Check service"):
        h = request("GET", "/healthz")
        if h.ok:
            d = h.data
            (st.success if d["status"] == "ok" else st.warning)(
                f"Service {d['status']} — models loaded: {d['model_loader']}, "
                f"database reachable: {d['data_client']} ({h.e2e_ms:.0f} ms round trip)")
    if "last_cold_start_s" in st.session_state:
        st.metric("Last cold-start wait", f"{st.session_state['last_cold_start_s']:.0f} s")
    st.caption("The free service sleeps when idle. The first request after a pause can be slow; "
               "that delay is shown, not hidden.")

tabs = st.tabs(["Concepts", "Encoder", "Decoder", "Encoder–Decoder",
                "Compare", "Latency History", "My Encoder Block"])

# ---------------------------------------------------------------------------
# 1. Concepts
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("Multi-head attention, derived")
    st.markdown("Let $X\\in\\mathbb{R}^{n\\times d_{\\text{model}}}$ be $n$ token vectors, with $h$ heads "
                "and per-head width $d_k=d_v=d_{\\text{model}}/h$.")
    st.markdown("**Step 1 — one head.** Project into queries, keys, values:")
    st.latex(r"Q_i=XW_i^{Q},\quad K_i=XW_i^{K},\quad V_i=XW_i^{V},\qquad "
             r"W_i^{Q},W_i^{K},W_i^{V}\in\mathbb{R}^{d_{\text{model}}\times d_k}")
    st.markdown("**Step 2 — scaled dot-product attention.**")
    st.latex(r"\mathrm{head}_i=\mathrm{softmax}\!\left(\frac{Q_iK_i^{\top}}{\sqrt{d_k}}\right)V_i")
    st.markdown("Why $\\sqrt{d_k}$? If entries of $q,k$ are independent with mean 0 and variance 1, "
                "then $q\\cdot k=\\sum_{j=1}^{d_k}q_jk_j$ has variance $d_k$. Dividing by $\\sqrt{d_k}$ "
                "restores variance 1 so the softmax does not saturate and gradients survive.")
    st.markdown("**Step 3 — concatenate the parallel heads and mix.**")
    st.latex(r"\mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^{O},"
             r"\qquad W^{O}\in\mathbb{R}^{h d_v\times d_{\text{model}}}")
    st.markdown("**Shape analysis**")
    st.table(pd.DataFrame({
        "Quantity": ["X", "Q_i, K_i, V_i", "Q_i K_iᵀ / √d_k", "softmax(·)", "head_i",
                     "Concat(head_1..head_h)", "MultiHead(X)"],
        "Shape": ["n × d_model", "n × d_k", "n × n", "n × n (rows sum to 1)", "n × d_v",
                  "n × (h·d_v) = n × d_model", "n × d_model"],
    }))
    st.markdown("Because $h\\,d_k=d_{\\text{model}}$, running $h$ small heads costs about the same as "
                "one big head, but each head can learn a different relation (the heatmaps on the "
                "other tabs show different heads doing different jobs).")

    st.header("Why positions must be injected")
    st.markdown("Self-attention has no sense of order. For any permutation matrix $P$, "
                "$\\mathrm{Attn}(PX)=P\\,\\mathrm{Attn}(X)$: shuffle the input and the output is shuffled "
                "the same way. With mean-pooling on top, the model's answer cannot depend on order "
                "at all. **The My Encoder Block tab shows this live.**")

    st.header("Sinusoidal vs learned vs rotary")
    st.latex(r"\mathrm{PE}_{(p,2i)}=\sin\!\big(p/10000^{2i/d}\big),\quad "
             r"\mathrm{PE}_{(p,2i+1)}=\cos\!\big(p/10000^{2i/d}\big)")
    st.markdown("Sinusoidal: $\\mathrm{PE}_{p+k}$ is a fixed rotation of $\\mathrm{PE}_p$, so relative "
                "offsets are easy to express. Rotary (RoPE) goes further: it rotates each query/key "
                "pair $(x_{2i},x_{2i+1})$ by an angle proportional to position,")
    st.latex(r"q_m'=R(m\Theta)\,q_m,\quad k_n'=R(n\Theta)\,k_n\;\Longrightarrow\;"
             r"{q_m'}^{\top}k_n'=q_m^{\top}R\big((n-m)\Theta\big)\,k_n")
    st.markdown("so the attention score depends **only on the relative offset** $n-m$.")
    st.table(pd.DataFrame({
        "": ["Where applied", "Learned parameters", "Relative position", "Longer than training",
             "Used by"],
        "Sinusoidal": ["Added to input embeddings", "None", "Implicit (linear rotation)",
                       "Works in principle, degrades in practice", "Original Transformer (2017)"],
        "Learned": ["Added to input embeddings", "max_len × d_model table", "Must be learned",
                    "Fails: no vector for unseen positions", "BERT, GPT-2"],
        "Rotary (RoPE)": ["Inside attention, on q and k", "None", "Built in (exact)",
                          "Best: can be stretched (position interpolation, NTK/YaRN)",
                          "Llama, Mistral, Qwen and most modern open LLMs"],
    }).set_index(""))
    st.markdown("**Why rotary dominates modern LLMs:** (1) it encodes *relative* distance, which is "
                "what language needs; (2) it adds no parameters and no extra input vectors; "
                "(3) because position acts on q and k only, the value path stays position-free; "
                "(4) its rotation frequencies can be rescaled to extend a model's context window "
                "after training, which learned tables cannot do.")
    pe = np.zeros((16, 32))
    pos = np.arange(16)[:, None]
    div = np.exp(np.arange(0, 32, 2) * (-np.log(10000.0) / 32))
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * div), np.cos(pos * div)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.imshow(pe, cmap="RdBu", aspect="auto")
    ax.set_xlabel("embedding dimension")
    ax.set_ylabel("position")
    ax.set_title("Sinusoidal positional encoding (the formula above)", fontsize=9)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Encoder
# ---------------------------------------------------------------------------
with tabs[1]:
    main, side = st.columns([3, 1])
    with side:
        archetype_sidebar(
            "Encoder",
            "Pick this when you need to **understand** a whole piece of text and put a label on it: "
            "is this email spam, is this review positive, which category does this ticket belong to? "
            "It reads everything at once, looks in both directions, and returns an answer, not new text. "
            "It is usually the smallest and cheapest of the three.")
    with main:
        st.header("Encoder — classify a sequence")
        st.caption("Task here: is the sequence a palindrome (reads the same both ways)?")
        raw = st.text_input("Symbols (1–5, comma-separated)", "2,4,5,3,3,5,4,2", key="enc_in")
        if st.button("Classify", type="primary", key="enc_go"):
            fresh("enc_out")
            seq = parse_seq(raw)
            if seq:
                with st.spinner("Calling the encoder…"):
                    res = request("POST", "/encoder/classify", {"sequence": seq})
                if res.ok:
                    st.session_state["enc_out"] = (seq, res)
        if "enc_out" in st.session_state:
            seq, res = st.session_state["enc_out"]
            d = res.data
            st.success(f"**{d['class_name']}** — confidence {d['confidence']:.1%}")
            latency_panel(d["latency_ms"], res)
            if not d["logged"]:
                st.warning("The service answered but could not write this run to the database.")
            heatmaps(d["attention"], [f"{i}:{t}" for i, t in enumerate(seq)],
                     [f"{i}:{t}" for i, t in enumerate(seq)], "Self-attention (rows sum to 1)")

# ---------------------------------------------------------------------------
# 3. Decoder
# ---------------------------------------------------------------------------
with tabs[2]:
    main, side = st.columns([3, 1])
    with side:
        archetype_sidebar(
            "Decoder",
            "Pick this when you need the computer to **write**: finish a sentence, draft a reply, "
            "answer a question in its own words. It produces text one piece at a time, each piece "
            "based only on what came before. This is the design behind chat assistants, and it is "
            "the most flexible, but also the most expensive to run at scale.")
    with main:
        st.header("Decoder — complete a palindrome")
        st.caption("Trained only on palindromes. Give it the start; it writes the rest, one symbol at a time.")
        raw = st.text_input("Start of the sequence (1–5)", "2,4,5,3", key="dec_in")
        total = st.slider("Final length", 4, 16, 8, key="dec_len")
        if st.button("Generate", type="primary", key="dec_go"):
            fresh("dec_out")
            prefix = parse_seq(raw)
            if prefix and len(prefix) >= total:
                st.error("The start must be shorter than the final length.")
            elif prefix:
                with st.spinner("Calling the decoder…"):
                    res = request("POST", "/decoder/generate", {"prefix": prefix, "total_len": total})
                if res.ok:
                    st.session_state["dec_out"] = res
        if "dec_out" in st.session_state:
            res = st.session_state["dec_out"]
            d = res.data
            st.success(f"Start {d['prefix']} → generated {d['generated']}  →  full: {d['tokens']}")
            latency_panel(d["latency_ms"], res)
            lab = [f"{i}:{t}" for i, t in enumerate(d["tokens"])]
            heatmaps(d["attention"], lab, lab, "Causal self-attention (each position sees only earlier ones)")

# ---------------------------------------------------------------------------
# 4. Encoder-Decoder
# ---------------------------------------------------------------------------
with tabs[3]:
    main, side = st.columns([3, 1])
    with side:
        archetype_sidebar(
            "Encoder–Decoder",
            "Pick this when you are **turning one thing into another**: translating a language, "
            "summarizing a long document, rewriting text in a new format. One half reads and "
            "understands the input; the other half writes the result while looking back at it. "
            "Good when the output is clearly derived from the input.")
    with main:
        st.header("Encoder–Decoder — reverse a sequence")
        st.caption("Task here: rewrite the sequence backwards. The cross-attention map shows where the "
                   "writer looks in the source for each output symbol.")
        raw = st.text_input("Symbols (1–5)", "1,2,3,4,5,5,4,3", key="ed_in")
        if st.button("Transform", type="primary", key="ed_go"):
            fresh("ed_out")
            seq = parse_seq(raw)
            if seq:
                with st.spinner("Calling the encoder–decoder…"):
                    res = request("POST", "/encdec/transduce", {"sequence": seq})
                if res.ok:
                    st.session_state["ed_out"] = res
        if "ed_out" in st.session_state:
            res = st.session_state["ed_out"]
            d = res.data
            (st.success if d["is_reverse"] else st.warning)(
                f"{d['source']} → {d['output']}  "
                f"({'correct reversal' if d['is_reverse'] else 'NOT a correct reversal: the tiny model made a mistake'})")
            latency_panel(d["latency_ms"], res)
            heatmaps(d["cross_attention"], [f"out {i}:{t}" for i, t in enumerate(d["output"])],
                     [f"src {i}:{t}" for i, t in enumerate(d["source"])],
                     "Cross-attention (a reversal shows up as an anti-diagonal)",
                     xlabel="source position", ylabel="output position")

# ---------------------------------------------------------------------------
# 5. Compare
# ---------------------------------------------------------------------------
with tabs[4]:
    main, side = st.columns([3, 1])
    with side:
        archetype_sidebar(
            "Choosing between them",
            "Need a **label**? Encoder. Need **new text**? Decoder. Need to **convert** one text into "
            "another? Encoder–Decoder. Running all three on one input is how you see the difference "
            "in speed and in what each is good at.")
    with main:
        st.header("Compare — one input, three archetypes")
        raw = st.text_input("Symbols (1–5)", "2,4,5,3,3,5,4,2", key="cmp_in")
        if st.button("Run all three", type="primary", key="cmp_go"):
            fresh("cmp_out")
            seq = parse_seq(raw)
            if seq:
                with st.spinner("Calling all three models…"):
                    res = request("POST", "/compare", {"sequence": seq})
                if res.ok:
                    st.session_state["cmp_out"] = res
        if "cmp_out" in st.session_state:
            res = st.session_state["cmp_out"]
            d = res.data
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Encoder")
                st.write(f"**{d['encoder']['class_name']}** ({d['encoder']['confidence']:.0%})")
                st.metric("Server-side", f"{d['encoder']['latency_ms']:.1f} ms")
            with c2:
                st.subheader("Decoder")
                st.write(f"First half → completed: {d['decoder']['tokens']}")
                st.metric("Server-side", f"{d['decoder']['latency_ms']:.1f} ms")
            with c3:
                st.subheader("Encoder–Decoder")
                st.write(f"Reversed: {d['encdec']['output']}")
                st.metric("Server-side", f"{d['encdec']['latency_ms']:.1f} ms")
            latency_panel(d["total_server_ms"], res)
            st.caption("Server-side total above is the sum of the three models; the end-to-end figure "
                       "is one round trip for the whole /compare call.")

# ---------------------------------------------------------------------------
# 6. Latency History
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Latency History")
    st.caption("Median server-side latency per model over time, read straight from the `benchmarks` "
               "materialized view in Supabase with the public anon key.")
    if st.button("Refresh & load", type="primary", key="lat_go"):
        fresh("lat_out")
        refreshed = request("GET", "/benchmarks")           # asks the service to refresh the view
        note = None if refreshed.ok else (
            "The service could not refresh the view, so this chart shows the data as of the "
            "last refresh and may be out of date.")
        try:
            rows = (supabase_anon().table("benchmarks").select("model,bucket,n,median_ms,p95_ms")
                    .order("bucket").limit(2000).execute().data)
            st.session_state["lat_out"] = (rows, note)
        except Exception as exc:
            st.error(f"Could not read the benchmarks view from Supabase ({type(exc).__name__}). "
                     "Check the Supabase project is running and the anon key is set, then try again.")
    if "lat_out" in st.session_state:
        rows, note = st.session_state["lat_out"]
        if note:
            st.warning(note)
        if not rows:
            st.info("No benchmark data yet. Use the model tabs, then press Refresh & load.")
        else:
            df = pd.DataFrame(rows)
            df["bucket"] = pd.to_datetime(df["bucket"])
            st.line_chart(df.pivot_table(index="bucket", columns="model", values="median_ms"),
                          y_label="median latency (ms)")
            st.dataframe(df, use_container_width=True)

# ---------------------------------------------------------------------------
# 7. My Encoder Block
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("My Encoder Block — positional encoding on vs. off")
    st.markdown("The encoder here is built from our hand-written block. Without positional encoding, "
                "attention plus mean-pooling cannot tell order, so a **rotated copy** of the sequence "
                "(same symbols, shifted) must get **identical** outputs. With it, order matters.")
    raw = st.text_input("Symbols (1–5)", "2,4,5,3,3,5,4,2", key="pe_in")
    if st.button("Run the ablation", type="primary", key="pe_go"):
        fresh("pe_out")
        seq = parse_seq(raw)
        if seq:
            rotated = seq[1:] + seq[:1]
            out, ok = {}, True
            with st.spinner("Calling the encoder four times…"):
                for name, s in (("original", seq), ("rotated copy", rotated)):
                    for pe_on in (True, False):
                        r = request("POST", "/encoder/classify",
                                    {"sequence": s, "use_positional_encoding": pe_on})
                        if not r.ok:
                            ok = False
                            break
                        out[(name, pe_on)] = (s, r)
                    if not ok:
                        break
            if ok:
                st.session_state["pe_out"] = out
    if "pe_out" in st.session_state:
        out = st.session_state["pe_out"]
        table = pd.DataFrame(
            {("Positional encoding ON" if on else "Positional encoding OFF"): {
                name: f"P(palindrome) = {out[(name, on)][1].data['probs'][1]:.4f}"
                for name in ("original", "rotated copy")} for on in (True, False)})
        st.table(table)
        off_o = out[("original", False)][1].data["probs"][1]
        off_r = out[("rotated copy", False)][1].data["probs"][1]
        if abs(off_o - off_r) < 1e-6:
            st.success("With positional encoding OFF the two rows are identical: the model cannot see order.")
        else:
            st.warning("The OFF values differ, which the theory says they should not. Check the service version.")
        c1, c2 = st.columns(2)
        for col, on in ((c1, True), (c2, False)):
            s, r = out[("original", on)]
            with col:
                st.markdown(f"**Original, positional encoding {'ON' if on else 'OFF'}**")
                latency_panel(r.data["latency_ms"], r)
                heatmaps([r.data["attention"][0]], [f"{i}:{t}" for i, t in enumerate(s)],
                         [f"{i}:{t}" for i, t in enumerate(s)], "Layer 1 attention")
