"""
src/a2/make_architecture.py
Generates clean vector diagrams (PDF + PNG) for Assignment 2:
1. outputs/a2/figures/architecture.pdf: Full end-to-end proposed architecture (Left-to-Right).
   - Shows Frozen vs Trained visual styles, legend, exact parameters, candidate union, 27 features, LambdaRank reranker.
2. outputs/a2/figures/workflow.pdf: Strict experimental protocol.
   - Shows Train queries (Grouped 5-Fold CV -> Retrain on full train) and Dev queries (Zero-leakage evaluation only),
   - plus 'Hidden Test Evaluation (Organizers only)' branch.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle

ROOT = Path(__file__).resolve().parent.parent.parent
FIG_DIR = ROOT / "outputs" / "a2" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", box_type="standard", fontsize=8.5):
    """
    Draw a stylish rounded box with title, subtitle, and badge.
    box_type:
      - 'standard': neutral light blue/cyan border
      - 'frozen': gray background with snowflake badge
      - 'trained': orange/amber border with flame/gear badge
      - 'output': green border
    """
    if box_type == "frozen":
        bg_color = "#f1f3f5"
        border_color = "#495057"
        badge_bg = "#343a40"
        badge_text = "❄ FROZEN"
        badge_color = "#ffffff"
    elif box_type == "trained":
        bg_color = "#fff4e6"
        border_color = "#d9480f"
        badge_bg = "#e8590c"
        badge_text = "★ TRAINED"
        badge_color = "#ffffff"
    elif box_type == "output":
        bg_color = "#ebfbee"
        border_color = "#2b8a3e"
        badge_bg = "#2f9e44"
        badge_text = "OUTPUT"
        badge_color = "#ffffff"
    else:  # standard
        bg_color = "#f8f9fa"
        border_color = "#1c7ed6"
        badge_bg = None

    # Rounded box
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        ec=border_color,
        fc=bg_color,
        lw=1.3,
        zorder=2
    )
    ax.add_patch(p)

    # Title & Subtitle
    if subtitle:
        ax.text(
            x + w / 2, y + h * 0.65, title,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            color="#212529", zorder=4
        )
        ax.text(
            x + w / 2, y + h * 0.32, subtitle,
            ha="center", va="center",
            fontsize=fontsize - 1.5,
            color="#495057", zorder=4,
            multialignment="center"
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            color="#212529", zorder=4
        )

    # Badge in top right corner if applicable
    if badge_bg:
        bw, bh = 0.082, 0.038
        bx, by = x + w - bw - 0.01, y + h - bh - 0.01
        badge = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.005,rounding_size=0.008",
            ec=None, fc=badge_bg, lw=0, zorder=5
        )
        ax.add_patch(badge)
        ax.text(
            bx + bw / 2, by + bh / 2, badge_text,
            ha="center", va="center",
            fontsize=5.5, fontweight="bold",
            color=badge_color, zorder=6
        )


def draw_arrow(ax, x1, y1, x2, y2, label="", label_pos=0.5, color="#495057", lw=1.2, rad=0.0):
    """Draw curved or straight arrow with label."""
    connectionstyle = f"arc3,rad={rad}" if rad != 0.0 else "arc3"
    ax.annotate(
        "",
        xy=(x2, y2), xycoords="data",
        xytext=(x1, y1), textcoords="data",
        arrowprops=dict(
            arrowstyle="->,head_width=0.3,head_length=0.4",
            color=color,
            lw=lw,
            connectionstyle=connectionstyle,
        ),
        zorder=3
    )
    if label:
        lx = x1 + (x2 - x1) * label_pos
        ly = y1 + (y2 - y1) * label_pos + (0.02 if rad >= 0 else -0.03)
        ax.text(
            lx, ly, label,
            ha="center", va="center",
            fontsize=6.5, color="#212529",
            bbox=dict(boxstyle="square,pad=0.15", fc="#ffffff", ec="none", alpha=0.85),
            zorder=5
        )


def make_architecture_diagram():
    """Build the full horizontal method architecture diagram."""
    fig, ax = plt.subplots(figsize=(13.2, 5.8), dpi=300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # Column X coordinates
    c1 = 0.00   # Raw Input
    c2 = 0.15   # Preprocessing
    c3 = 0.32   # Stage 1 Retrievers (BM25 & BGE)
    c4 = 0.49   # Union Candidate Pool
    c5 = 0.63   # Feature Extraction (27 feats)
    c6 = 0.79   # LambdaRank Reranker
    c7 = 0.92   # Output & Evaluation

    # 1. Raw Input
    draw_box(
        ax, c1, 0.38, 0.11, 0.38,
        "1. Raw Input",
        "• Query Q (Temporal\n  Need / English SE)\n• Domain Corpus C\n  (Quant, Law, Work)",
        "standard", fontsize=8.0
    )

    # 2. Preprocessing
    draw_box(
        ax, c2, 0.58, 0.13, 0.26,
        "2a. Lexical Prep",
        "• Lowercasing\n• Alphanumeric tokens\n• Regex (1000–2099)",
        "standard", fontsize=8.0
    )
    draw_box(
        ax, c2, 0.18, 0.13, 0.26,
        "2b. Dense Prep",
        "• Raw text strings\n• Query prefix prep:\n  'Represent this sentence...'",
        "standard", fontsize=8.0
    )

    # Arrows 1 -> 2
    draw_arrow(ax, c1 + 0.11, 0.62, c2, 0.71, color="#1c7ed6")
    draw_arrow(ax, c1 + 0.11, 0.45, c2, 0.31, color="#1c7ed6")

    # 3. Stage 1 Retrievers (BM25 vs BGE)
    draw_box(
        ax, c3, 0.58, 0.13, 0.28,
        "3a. BM25 Index",
        "• Python BM25\n• k1=0.9, b=0.4\n• Top-100 candidates",
        "standard", fontsize=8.0
    )
    draw_box(
        ax, c3, 0.18, 0.13, 0.28,
        "3b. BGE Bi-Encoder",
        "• bge-small-en-v1.5\n• 384-dim embeddings\n• Max seq len: 256\n• Top-100 cosine sim",
        "frozen", fontsize=8.0
    )

    # Arrows 2 -> 3
    draw_arrow(ax, c2 + 0.13, 0.71, c3, 0.72, label="Tokens")
    draw_arrow(ax, c2 + 0.13, 0.31, c3, 0.32, label="Prefix text")

    # 4. Candidate Pool Union
    draw_box(
        ax, c4, 0.38, 0.105, 0.38,
        "4. Candidate Union",
        "• Pool = BM25 ∪ Dense\n• ~185–195 docs / query\n• Sentinels: rank=101,\n  min-score for missing\n• Macro Recall: 67.4%",
        "standard", fontsize=8.0
    )

    # Arrows 3 -> 4
    draw_arrow(ax, c3 + 0.13, 0.70, c4, 0.62, label="Top-100", rad=-0.08)
    draw_arrow(ax, c3 + 0.13, 0.32, c4, 0.48, label="Top-100", rad=0.08)

    # 5. Feature Extraction (27 Features in 5 Groups)
    draw_box(
        ax, c5, 0.22, 0.125, 0.64,
        "5. Feature Extraction\n(27 Features)",
        "① Lexical (7):\n  bm25, tfidf, jaccard...\n② Dense (4):\n  dense_score, norm...\n③ Positional (3):\n  ranks, in_bm25/dense\n④ Fusion (1):\n  RRF rank_fusion\n⑤ Temporal (11):\n  min/mean year dist,\n  coverage, spans, ranges\n• Leakage-free corpus IDF",
        "standard", fontsize=7.8
    )

    # Arrow 4 -> 5
    draw_arrow(ax, c4 + 0.105, 0.57, c5, 0.57, label="Candidates")

    # 6. LightGBM LambdaRank Reranker
    draw_box(
        ax, c6, 0.38, 0.10, 0.38,
        "6. LambdaRank",
        "• LightGBM Ranker\n• obj: lambdarank\n• metric: ndcg@10\n• 200 trees, 31 leaves\n• 50 negs downsample\n• 73 Train Queries",
        "trained", fontsize=8.0
    )

    # Arrow 5 -> 6
    draw_arrow(ax, c5 + 0.125, 0.57, c6, 0.57, label="27 Feats")

    # 7. Output & Evaluation
    draw_box(
        ax, c7, 0.38, 0.095, 0.38,
        "7. Evaluation",
        "• Top-10 TREC run\n• pytrec_eval harness\n• Macro nDCG@10\n• MAP@10, Recall@10\n• MRR",
        "output", fontsize=8.0
    )

    # Arrow 6 -> 7
    draw_arrow(ax, c6 + 0.10, 0.57, c7, 0.57, label="Reranked")

    # Legend at bottom
    leg_y = 0.05
    # Standard Box
    p_std = FancyBboxPatch((0.15, leg_y), 0.025, 0.035, boxstyle="round,pad=0.005", ec="#1c7ed6", fc="#f8f9fa", lw=1.2)
    ax.add_patch(p_std)
    ax.text(0.185, leg_y + 0.017, "Deterministic / Rule-based Component", va="center", fontsize=8.0, color="#212529")

    # Frozen Box
    p_frz = FancyBboxPatch((0.44, leg_y), 0.025, 0.035, boxstyle="round,pad=0.005", ec="#495057", fc="#f1f3f5", lw=1.2)
    ax.add_patch(p_frz)
    ax.text(0.475, leg_y + 0.017, "❄ Frozen Pretrained Model (Zero training on task)", va="center", fontsize=8.0, color="#212529")

    # Trained Box
    p_trn = FancyBboxPatch((0.74, leg_y), 0.025, 0.035, boxstyle="round,pad=0.005", ec="#d9480f", fc="#fff4e6", lw=1.2)
    ax.add_patch(p_trn)
    ax.text(0.775, leg_y + 0.017, "★ Trained Component (Tuned on 73 train queries only)", va="center", fontsize=8.0, color="#212529")

    out_pdf = FIG_DIR / "architecture.pdf"
    out_png = FIG_DIR / "architecture.png"
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved architecture diagram to {out_pdf} and {out_png}")


def make_workflow_diagram():
    """Build the experimental workflow protocol diagram."""
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # Header title
    ax.text(
        0.5, 0.95, "Experimental Training, Cross-Validation & Evaluation Protocol",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#111827"
    )

    # 1. Train Queries Flow (Top Half)
    draw_box(
        ax, 0.02, 0.52, 0.18, 0.32,
        "Train Split (73 Queries)",
        "• quant: 24 queries\n• law: 24 queries\n• workplace: 25 queries\n• 13,882 pairs (141 pos)",
        "standard", fontsize=8.0
    )

    draw_box(
        ax, 0.28, 0.52, 0.25, 0.32,
        "Grouped 5-Fold CV",
        "• StratifiedGroupKFold on Domain\n• Grouped by query_id\n• Grid: n_est ∈ {50, 100, 200, 400},\n  leaves ∈ {7, 15, 31}\n• Best: n_est=200, leaves=31",
        "trained", fontsize=8.0
    )

    draw_box(
        ax, 0.60, 0.52, 0.22, 0.32,
        "Full Retraining (5 Seeds)",
        "• Seeds: 42, 43, 44, 45, 46\n• Train on all 73 train queries\n• 50 negs/query downsampled\n• Save models to checkpoints/",
        "trained", fontsize=8.0
    )

    # Arrows for Train
    draw_arrow(ax, 0.20, 0.68, 0.28, 0.68, label="CV folds", color="#d9480f")
    draw_arrow(ax, 0.53, 0.68, 0.60, 0.68, label="Best hparams", color="#d9480f")

    # 2. Dev Queries Flow (Bottom Left/Center)
    draw_box(
        ax, 0.02, 0.08, 0.22, 0.32,
        "Dev Split (32 Queries)",
        "• quant: 10, law: 11, work: 11\n• 6,150 candidate pairs\n• ❄ ZERO DEV LEAKAGE\n• NEVER used for tuning/CV",
        "frozen", fontsize=8.0
    )

    draw_box(
        ax, 0.40, 0.08, 0.26, 0.32,
        "Dev Evaluation (Inference)",
        "• Scored once per seed\n• pytrec_eval (nDCG@10)\n• 95% Bootstrap CI over queries\n• 10,000 paired permutations",
        "output", fontsize=8.0
    )

    # 3. Hidden Test (Bottom Right)
    draw_box(
        ax, 0.74, 0.08, 0.24, 0.32,
        "Hidden Test Evaluation",
        "• 13 Unseen Domains\n• Run exclusively by\n  Task Organizers\n• Zero access during A1/A2",
        "standard", fontsize=8.0
    )

    # Connections to Dev
    draw_arrow(ax, 0.24, 0.24, 0.40, 0.24, label="Features", color="#2b8a3e")
    draw_arrow(ax, 0.71, 0.52, 0.53, 0.40, label="Seed Checkpoints", color="#d9480f", rad=0.1)

    # Connection to Hidden Test
    draw_arrow(ax, 0.82, 0.52, 0.86, 0.40, label="Docker Submission", color="#495057", rad=-0.1)

    out_pdf = FIG_DIR / "workflow.pdf"
    out_png = FIG_DIR / "workflow.png"
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved workflow diagram to {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_architecture_diagram()
    make_workflow_diagram()
