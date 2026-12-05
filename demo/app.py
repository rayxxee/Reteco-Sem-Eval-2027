"""
demo/app.py
Local checkpoint-only interactive demo for RETECO SemEval-2027 Sub-track 1a (Assignment 3).
Loads ONLY the saved LightGBM checkpoint (outputs/a3/checkpoints/final_proposed_a3_seed42.txt)
and pre-bundled dev data (demo/data/dev_demo_bundle.json). Zero external APIs or credentials.

Run:
    py -3.12 demo/app.py
Then open http://127.0.0.1:8501 in a browser.
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = ROOT / "outputs" / "a3" / "checkpoints" / "final_proposed_a3_seed42.txt"
META_PATH = ROOT / "outputs" / "a3" / "checkpoints" / "final_proposed_a3_meta.json"
BUNDLE_PATH = ROOT / "demo" / "data" / "dev_demo_bundle.json"

FEATURE_GROUPS = {
    "dense": ["dense_score", "dense_rank", "dense_score_norm", "dense_score_z"],
    "lexical": [
        "bm25_score", "bm25_norm", "bm25_rank", "tfidf_cosine", "reciprocal_rank",
        "jaccard_overlap", "len_query", "len_doc", "log_len_doc", "len_ratio",
        "in_bm25", "in_dense", "rank_fusion",
    ],
    "temporal": [
        "has_year_query", "has_year_doc", "year_overlap", "year_overlap_frac",
        "min_year_distance", "mean_year_distance", "query_year_coverage",
        "doc_year_count", "doc_year_span", "has_year_range_query", "range_covered",
    ],
    "temporal_parse": [
        "tp_has_constraint", "tp_has_year_bound", "tp_satisfies_bound",
        "tp_violation_dist", "tp_soft_boost",
    ],
    "cross_encoder": [
        "ce_minilm_score", "in_ce_minilm_top50", "ce_minilm_norm", "ce_minilm_z",
    ],
}

PRESET_IDS = [
    ("169903_1225", "Top Win: Workplace (+0.584)"),
    ("102830_840", "Top Win: Law (+0.219)"),
    ("70819_1086", "Top Win: Quant (+0.193)"),
    ("74929_1079", "Failure: Pool Miss (Quant)"),
    ("70097_1088", "Failure: Temporal Mismatch (Quant)"),
    ("101678_842", "Failure: Partial Gold (Law)"),
    ("102419_841", "Failure: Lex-Sem Gap (Law)"),
]

app = FastAPI(title="RETECO A3 Checkpoint Demo")

booster = lgb.Booster(model_file=str(CKPT_PATH))
meta = json.loads(META_PATH.read_text(encoding="utf-8"))
bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
FEATURES: List[str] = bundle["features"]
FEAT_INDEX: Dict[str, int] = {f: i for i, f in enumerate(FEATURES)}
QUERY_MAP: Dict[str, dict] = {q["query_id"]: q for q in bundle["queries"]}


def compute_ndcg10(labels_ranked: List[int], total_gold: int) -> float:
    if total_gold <= 0:
        return 0.0
    dcg = sum((1.0 / math.log2(i + 2)) for i, rel in enumerate(labels_ranked[:10]) if rel > 0)
    idcg = sum((1.0 / math.log2(i + 2)) for i in range(min(10, total_gold)))
    return (dcg / idcg) if idcg > 0 else 0.0


class RankRequest(BaseModel):
    query_id: str
    active_groups: Dict[str, bool] = {g: True for g in FEATURE_GROUPS}


@app.get("/api/queries")
def list_queries():
    preset_lookup = {qid: label for qid, label in PRESET_IDS}
    items = []
    for q in bundle["queries"]:
        items.append({
            "query_id": q["query_id"],
            "domain": q["domain"],
            "category": q["category"],
            "dense_ndcg10": q["dense_ndcg10"],
            "prop_seed42_ndcg10": q["prop_seed42_ndcg10"],
            "delta_ndcg10": q["delta_ndcg10"],
            "gold_count": q["gold_count"],
            "preset_label": preset_lookup.get(q["query_id"]),
            "title": q["query_text"][:90] + ("..." if len(q["query_text"]) > 90 else ""),
        })
    return {
        "queries": items,
        "presets": [{"query_id": qid, "label": lbl} for qid, lbl in PRESET_IDS],
        "cv_config": meta["best_cv_config"],
    }


@app.post("/api/rank")
def rank_query(req: RankRequest):
    q = QUERY_MAP.get(req.query_id)
    if q is None:
        raise HTTPException(status_code=404, detail=f"Unknown query_id: {req.query_id}")

    cands = q["candidates"]
    X = np.array([c["features"] for c in cands], dtype=np.float32)

    disabled_feats = []
    for grp, feats in FEATURE_GROUPS.items():
        if not req.active_groups.get(grp, True):
            for fname in feats:
                X[:, FEAT_INDEX[fname]] = 0.0
                disabled_feats.append(fname)

    scores = booster.predict(X)
    contribs = booster.predict(X, pred_contrib=True)  # shape (N, n_features + 1)

    # Sort descending by live LightGBM score (tie-break dense_rank ascending)
    order = sorted(range(len(cands)), key=lambda i: (-float(scores[i]), cands[i]["dense_rank"]))
    dense_order = sorted(range(len(cands)), key=lambda i: cands[i]["dense_rank"])

    prop_ndcg10 = compute_ndcg10([cands[i]["label"] for i in order], q["gold_count"])
    dense_ndcg10 = compute_ndcg10([cands[i]["label"] for i in dense_order], q["gold_count"])

    def pack_row(idx: int, new_rank: int) -> dict:
        c = cands[idx]
        grp_shap = {}
        for grp, feats in FEATURE_GROUPS.items():
            grp_shap[grp] = round(float(sum(contribs[idx, FEAT_INDEX[f]] for f in feats)), 4)
        top_feats = sorted(
            [(FEATURES[j], float(contribs[idx, j]), float(X[idx, j])) for j in range(len(FEATURES))],
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:4]
        return {
            "rank": new_rank,
            "doc_id": c["doc_id"],
            "is_gold": c["label"] > 0,
            "dense_rank": c["dense_rank"],
            "dense_score": c["dense_score"],
            "lgbm_score": round(float(scores[idx]), 5),
            "rank_delta": int(c["dense_rank"] - new_rank),
            "snippet": c["snippet"],
            "group_shap": grp_shap,
            "top_features": [
                {"name": n, "shap": round(s, 4), "value": round(v, 4)} for n, s, v in top_feats
            ],
        }

    prop_top10 = [pack_row(idx, r + 1) for r, idx in enumerate(order[:10])]
    dense_top10 = [pack_row(idx, r + 1) for r, idx in enumerate(dense_order[:10])]
    gold_ranks = [
        {"doc_id": cands[idx]["doc_id"], "new_rank": r + 1, "dense_rank": cands[idx]["dense_rank"]}
        for r, idx in enumerate(order)
        if cands[idx]["label"] > 0
    ]

    return {
        "query_id": q["query_id"],
        "domain": q["domain"],
        "category": q["category"],
        "query_text": q["query_text"],
        "gold_ids": q["gold_ids"],
        "gold_count": q["gold_count"],
        "temporal_parse": q["temporal_parse"],
        "disabled_features": disabled_feats,
        "dense_ndcg10": round(dense_ndcg10, 4),
        "live_ndcg10": round(prop_ndcg10, 4),
        "delta_ndcg10": round(prop_ndcg10 - dense_ndcg10, 4),
        "gold_ranks": gold_ranks,
        "dense_top10": dense_top10,
        "proposed_top10": prop_top10,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RETECO Sub-track 1a — Checkpoint-Only Demo</title>
<style>
  :root {
    --bg: #f6f8fb; --card: #ffffff; --border: #dce3ec; --ink: #172130;
    --muted: #5a6a80; --blue: #0072B2; --green: #009E73; --orange: #D55E00;
    --purple: #CC79A7; --gold-bg: #e7f8f2; --gold-bd: #009E73;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); }
  header { background: #0f1c2e; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  header h1 { margin: 0; font-size: 18px; font-weight: 700; }
  header .sub { font-size: 12px; color: #b7c7dc; }
  .wrap { max-width: 1380px; margin: 16px auto; padding: 0 18px 28px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(15,28,46,0.04); }
  .row { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
  .chip { border: 1px solid var(--border); background: #f2f5f9; color: var(--ink); padding: 6px 11px; border-radius: 999px; font-size: 12px; cursor: pointer; font-weight: 600; transition: 0.15s; }
  .chip:hover { border-color: var(--blue); background: #eaf3fb; }
  .chip.active { background: var(--blue); color: #fff; border-color: var(--blue); }
  .chip.fail { border-color: #f0c2b0; background: #fff4ef; color: #9c3d00; }
  .chip.fail.active { background: var(--orange); color: #fff; border-color: var(--orange); }
  select { padding: 7px 10px; border-radius: 7px; border: 1px solid var(--border); font-size: 13px; min-width: 340px; }
  .toggles { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 8px; font-size: 13px; }
  .toggles label { display: flex; align-items: center; gap: 5px; cursor: pointer; background: #f4f6fa; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); }
  .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-top: 10px; }
  .kpi { background: #f8fafd; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 21px; font-weight: 700; margin-top: 2px; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 960px) { .cols { grid-template-columns: 1fr; } }
  .doc-item { border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 9px; background: #fff; }
  .doc-item.gold { background: var(--gold-bg); border-color: var(--gold-bd); }
  .doc-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 700; margin-bottom: 5px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .b-gold { background: var(--green); color: #fff; }
  .b-up { background: #e1f5ee; color: #006b4f; }
  .b-dn { background: #fdece6; color: #a13d00; }
  .b-cat { background: #eef2f7; color: #334155; }
  .snip { font-size: 12.5px; color: #2b384c; line-height: 1.42; margin: 4px 0 6px; }
  .shap-row { display: flex; gap: 6px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }
  .shap-pill { background: #f1f5f9; border: 1px solid #dbe3ee; border-radius: 4px; padding: 1px 6px; }
  .qbox { font-size: 13px; line-height: 1.48; color: #1e293b; background: #f8fafc; border-left: 3px solid var(--blue); padding: 9px 12px; border-radius: 4px; margin-top: 8px; max-height: 115px; overflow-y: auto; }
</style>
</head>
<body>
<header>
  <div>
    <h1>RETECO SemEval-2027 (Sub-track 1a) — Checkpoint-Only Interactive Demo</h1>
    <div class="sub">Model: <code>final_proposed_a3_seed42.txt</code> (5-group LambdaRank, 37 features, 18 trees, 7 leaves) &bull; Offline cached dev bundle (32 queries)</div>
  </div>
  <div class="sub">Zero external APIs &bull; Live LightGBM inference + TreeSHAP attribution</div>
</header>

<div class="wrap">
  <div class="card">
    <div class="row">
      <div><strong>Select Dev Query:</strong></div>
      <select id="qSelect"></select>
      <span id="catBadge" class="badge b-cat"></span>
    </div>
    <div class="presets" id="presetBar"></div>
    <div style="margin-top:10px; font-size:12.5px; font-weight:600; color:var(--muted);">
      Live Feature-Group Ablation Toggles (zeroes disabled columns before <code>booster.predict</code>):
    </div>
    <div class="toggles" id="toggleBar"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;">
      <div><strong id="qHeader"></strong></div>
      <div id="tempParseBox" style="font-size:12px; color:var(--muted);"></div>
    </div>
    <div class="qbox" id="qText"></div>
    <div class="metrics-grid">
      <div class="kpi"><div class="lbl">Frozen Dense-512 nDCG@10</div><div class="val" id="kDense">-</div></div>
      <div class="kpi"><div class="lbl">Proposed-A3 Live nDCG@10</div><div class="val" id="kLive">-</div></div>
      <div class="kpi"><div class="lbl">nDCG@10 Delta</div><div class="val" id="kDelta">-</div></div>
      <div class="kpi"><div class="lbl">Gold Docs in Pool</div><div class="val" id="kGold">-</div></div>
    </div>
  </div>

  <div class="cols">
    <div class="card">
      <h3 style="margin:0 0 10px; font-size:15px;">Baseline: Frozen Dense-512 (Top 10)</h3>
      <div id="denseList"></div>
    </div>
    <div class="card">
      <h3 style="margin:0 0 10px; font-size:15px;">Proposed-A3 Full: Live Checkpoint Ranking (Top 10)</h3>
      <div id="propList"></div>
    </div>
  </div>
</div>

<script>
const GROUPS = [
  ["dense", "Dense Bi-Encoder (4)"],
  ["lexical", "Lexical & Length (13)"],
  ["temporal", "A2 Temporal Overlap (11)"],
  ["temporal_parse", "Temporal Parse (5)"],
  ["cross_encoder", "MiniLM Cross-Encoder (4)"]
];
let state = { qid: "169903_1225", active: { dense: true, lexical: true, temporal: true, temporal_parse: true, cross_encoder: true }, presets: [] };

async function init() {
  const res = await fetch("/api/queries");
  const data = await res.json();
  state.presets = data.presets;

  const sel = document.getElementById("qSelect");
  data.queries.forEach(q => {
    const opt = document.createElement("option");
    opt.value = q.query_id;
    opt.textContent = `[${q.domain}] ${q.query_id} (${q.category}, Δ=${q.delta_ndcg10 >= 0 ? "+" : ""}${q.delta_ndcg10.toFixed(3)}) — ${q.title}`;
    sel.appendChild(opt);
  });
  sel.value = state.qid;
  sel.onchange = () => { state.qid = sel.value; renderPresets(); runRank(); };

  const tbar = document.getElementById("toggleBar");
  GROUPS.forEach(([key, lbl]) => {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = true;
    cb.onchange = () => { state.active[key] = cb.checked; runRank(); };
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(lbl));
    tbar.appendChild(lab);
  });

  renderPresets();
  await runRank();
}

function renderPresets() {
  const bar = document.getElementById("presetBar");
  bar.innerHTML = "";
  state.presets.forEach(p => {
    const btn = document.createElement("button");
    const isFail = p.label.startsWith("Failure:");
    btn.className = "chip" + (isFail ? " fail" : "") + (p.query_id === state.qid ? " active" : "");
    btn.textContent = p.label;
    btn.onclick = () => {
      state.qid = p.query_id;
      document.getElementById("qSelect").value = p.query_id;
      renderPresets();
      runRank();
    };
    bar.appendChild(btn);
  });
}

function renderDocCard(d, isProposed) {
  const deltaBadge = isProposed
    ? (d.rank_delta > 0 ? `<span class="badge b-up">▲ +${d.rank_delta}</span>`
       : (d.rank_delta < 0 ? `<span class="badge b-dn">▼ ${d.rank_delta}</span>` : `<span class="badge b-cat">= 0</span>`))
    : "";
  const goldBadge = d.is_gold ? `<span class="badge b-gold">GOLD</span>` : "";
  const shapHtml = isProposed
    ? `<div class="shap-row">
         <span class="shap-pill">CE: ${d.group_shap.cross_encoder >= 0 ? "+" : ""}${d.group_shap.cross_encoder}</span>
         <span class="shap-pill">Dense: ${d.group_shap.dense >= 0 ? "+" : ""}${d.group_shap.dense}</span>
         <span class="shap-pill">Lex: ${d.group_shap.lexical >= 0 ? "+" : ""}${d.group_shap.lexical}</span>
         <span class="shap-pill">Temp: ${(d.group_shap.temporal + d.group_shap.temporal_parse) >= 0 ? "+" : ""}${(d.group_shap.temporal + d.group_shap.temporal_parse).toFixed(4)}</span>
       </div>`
    : `<div class="shap-row"><span class="shap-pill">Cosine: ${d.dense_score}</span></div>`;

  return `<div class="doc-item ${d.is_gold ? "gold" : ""}">
    <div class="doc-head">
      <span>#${d.rank} &middot; <code>${d.doc_id}</code> ${goldBadge} ${deltaBadge}</span>
      <span style="color:var(--muted); font-weight:600;">${isProposed ? "LGBM " + d.lgbm_score : "Dense #" + d.dense_rank}</span>
    </div>
    <div class="snip">${d.snippet}</div>
    ${shapHtml}
  </div>`;
}

async function runRank() {
  const res = await fetch("/api/rank", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query_id: state.qid, active_groups: state.active })
  });
  const d = await res.json();
  document.getElementById("qHeader").textContent = `Domain: ${d.domain} | Query ID: ${d.query_id} | Gold Docs: ${d.gold_count}`;
  const cb = document.getElementById("catBadge");
  cb.textContent = `Category: ${d.category}`;
  cb.style.background = d.category === "success" ? "#e1f5ee" : "#fdece6";
  cb.style.color = d.category === "success" ? "#006b4f" : "#9c3d00";

  const tp = d.temporal_parse;
  document.getElementById("tempParseBox").textContent =
    `Temporal Parse: ${tp.constraint_type} | Hard Bound: ${tp.has_year_bound} | Years: [${(tp.explicit_years || []).join(", ")}]`;
  document.getElementById("qText").textContent = d.query_text;

  document.getElementById("kDense").textContent = d.dense_ndcg10.toFixed(4);
  document.getElementById("kLive").textContent = d.live_ndcg10.toFixed(4);
  const kDelta = document.getElementById("kDelta");
  kDelta.textContent = `${d.delta_ndcg10 >= 0 ? "+" : ""}${d.delta_ndcg10.toFixed(4)}`;
  kDelta.style.color = d.delta_ndcg10 > 0 ? "#009E73" : (d.delta_ndcg10 < 0 ? "#D55E00" : "#5a6a80");

  const gr = d.gold_ranks.length
    ? d.gold_ranks.map(g => `#${g.new_rank} (was #${g.dense_rank})`).join(", ")
    : "0 in Top-100 (Pool Miss)";
  document.getElementById("kGold").textContent = gr;
  document.getElementById("kGold").style.fontSize = d.gold_ranks.length ? "14px" : "15px";

  document.getElementById("denseList").innerHTML = d.dense_top10.map(x => renderDocCard(x, false)).join("");
  document.getElementById("propList").innerHTML = d.proposed_top10.map(x => renderDocCard(x, true)).join("");
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
