"""
demo/a3h/app.py -- A3 (hybrid) demo: Dense-256 vs S5 vs Proposed (final) on the RETECO 1a dev queries.

Run:   streamlit run demo/a3h/app.py
Needs only demo/a3h/data/bundle.json (scripted mode: precomputed runs + cached cross-encoder scores; no models,
no corpus, no network). If the RETECO corpus is present under data/raw/track1_tempo/<domain>/documents.jsonl,
document snippets are shown as well.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE = HERE / "data" / "bundle.json"
CORPUS = ROOT / "data" / "raw" / "track1_tempo"
SYSTEMS = ["BM25", "Dense-256", "S5 (A2 LambdaRank, seed 42)", "Proposed (final)"]


@st.cache_data
def load_bundle():
    return json.loads(BUNDLE.read_text(encoding="utf-8"))


@lru_cache(maxsize=3)
def corpus_texts(domain: str) -> dict:
    path = CORPUS / domain / "documents.jsonl"
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["id"]] = r.get("content", "")
    return out


def strip_html(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)).strip()


def nearest_query(text: str, queries: list) -> dict:
    """Custom queries cannot be encoded without torch; pick the most similar dev query by word overlap."""
    toks = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
    t = toks(text)
    return max(queries, key=lambda q: len(t & toks(q["text"])) / (len(t | toks(q["text"])) or 1))


def main():
    st.set_page_config(page_title="RETECO 1a: A3 demo", layout="wide", initial_sidebar_state="expanded")
    st.markdown("<style>section[data-testid='stSidebar']{transition:none !important;}</style>", unsafe_allow_html=True)
    b = load_bundle()
    qs = b["queries"]
    st.title("RETECO 1a: dense vs LambdaRank vs Proposed (final)")
    st.info("**Scripted mode** (saved runs and cached cross-encoder scores): no model is loaded; all results are from the single dev evaluation. "
            "Proposed (final) = %.1f · dense + %.1f · MiniLM cross-encoder (query-normalised)." % (b["alpha"], 1 - b["alpha"]))

    with st.sidebar:
        st.header("Query")
        mode = st.radio("Choose", ["Curated cases", "Dev query", "Custom query"])
        if mode == "Curated cases":
            cur = [q for q in qs if q["curated"]]
            ids = [x["query_id"] for x in cur]
            start = ids.index(st.query_params["q"]) if st.query_params.get("q") in ids else 0
            q = st.selectbox("Case", cur, index=start, format_func=lambda q: f"{q['query_id']}: {q['curated']}")
        elif mode == "Dev query":
            dom = st.selectbox("Domain", ["quant", "law", "workplace"])
            sub = [x for x in qs if x["domain"] == dom]
            q = st.selectbox("Query", sub, format_func=lambda x: f"{x['query_id']}: {strip_html(x['text'])[:70]}")
        else:
            text = st.text_area("Your query", "How do funds report returns when money is added or withdrawn?")
            q = nearest_query(text, qs)
            st.warning("Live retrieval for new queries needs the dense and cross-encoder models (torch), which this "
                       "build does not load. Showing the most similar dev query instead.")
        deep = st.query_params.get("q")   # deep link, e.g. ?q=78710_1068 (used for screenshots)
        if deep and any(x["query_id"] == deep for x in qs):
            q = next(x for x in qs if x["query_id"] == deep)
            st.caption(f"Opened via link: {deep}")
        show = st.multiselect("Systems", SYSTEMS, default=["Dense-256", "S5 (A2 LambdaRank, seed 42)", "Proposed (final)"])

    snippets = st.query_params.get("snippets", "1") != "0"   # ?snippets=0 hides corpus text (screenshots)
    texts = corpus_texts(q["domain"]) if snippets else {}
    st.subheader(f"{q['query_id']} ({q['domain']})")
    st.markdown(strip_html(q["text"])[:1200])
    st.caption("Query text: Stack Exchange via TEMPO/RETECO, CC BY-SA 4.0. "
               + ("Document snippets from the local RETECO corpus." if texts else "Corpus not found locally: document ids only."))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gold documents", len(q["gold"]))
    c2.metric("Gold in candidate pool", f"{len(q['gold_in_pool'])}/{len(q['gold'])}")
    c3.metric("Pool size", q["pool_size"])
    c4.metric("From BM25@100 / Dense@100", f"{q['pool_from_bm25']} / {q['pool_from_dense']}")
    if not q["gold_in_pool"]:
        st.error("No gold document is in the candidate pool: no reranker can fix this query (E-RECALL).")

    st.markdown("### Per-query metrics")
    met = pd.DataFrame({s: q["systems"][s]["metrics"] for s in SYSTEMS}).T.rename(
        columns={"ndcg10": "nDCG@10", "r10": "R@10", "mrr": "MRR"})
    st.dataframe(met.style.format("{:.3f}"), width="stretch")

    st.markdown("### Top 10 side by side (★ = gold)")
    cols = st.columns(max(len(show), 1))
    for col, s in zip(cols, show):
        with col:
            st.markdown(f"**{s}**")
            rows = []
            for rank, (d, score) in enumerate(q["systems"][s]["top10"], 1):
                g = "★" if d in q["gold"] else ""
                same = "yes" if d.split("/", 1)[-1].split("_")[0] == q["query_id"].split("_")[0] else ""
                rows.append({"#": rank, "gold": g, "doc": d.split("/", 1)[-1].removesuffix(".txt"), "thread": same,
                             "score": score})
            st.dataframe(pd.DataFrame(rows).set_index("#"), width="stretch", height=390)

    st.markdown("### Explain one document")
    cand = list(q["docs"])
    default = next((d for d in cand if q["docs"][d]["gold"]), cand[0])
    d = st.selectbox("Document", cand, index=cand.index(default),
                     format_func=lambda x: ("★ " if q["docs"][x]["gold"] else "") + x)
    info = q["docs"][d]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Ranks**: BM25 {info['bm25_rank'] or 'not in top 100'}, "
                    f"dense {info['dense_rank'] or 'not in top 100'}")
        p = info["proposed"]
        st.markdown(f"**Proposed (final) score** {p['score']:.3f} = dense term {p['dense_term']:.3f} "
                    f"+ cross-encoder term {p['ce_term']:.3f} (MiniLM logit {p['ce_logit']:.2f})")
        if texts.get(d):
            st.text_area("Document snippet", strip_html(texts[d])[:1500], height=220)
        st.dataframe(pd.Series(info["features"], name="value").to_frame(), height=300, width="stretch")
    with right:
        st.markdown("**S5: TreeSHAP contribution per feature** (positive pushes the document up)")
        shap = pd.Series(info["s5_shap"]).sort_values(key=abs, ascending=False).head(12)
        df = shap.rename("contribution").rename_axis("feature").reset_index()
        df["direction"] = df.contribution.map(lambda v: "pushes up" if v > 0 else "pushes down")
        chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("contribution:Q", title="SHAP contribution"),
            y=alt.Y("feature:N", sort=list(df.feature), title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["pushes up", "pushes down"],
                                                           range=["#257de0", "#f47230"]), legend=alt.Legend(title=None)),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.4f")]).properties(height=380)
        st.altair_chart(chart, width="stretch")
        st.caption(f"Base value {info['s5_shap_base']:.3f}; exact TreeSHAP of the seed-42 S5 model "
                   f"(identical to the published A2 run, check max |Δ nDCG| = {b['s5_check_max_abs_diff_vs_published']}).")


if __name__ == "__main__":
    main()
