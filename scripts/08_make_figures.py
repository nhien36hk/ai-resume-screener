"""Vẽ 4 hình minh họa cho Chương 4 luận văn (PNG 300 DPI) và kiểm tra khớp số liệu."""
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from src.config import ARTIFACTS_DIR, DEFAULT_EMBEDDING_MODEL, DEFAULT_SEEDS, MAX_SEQ_LENGTH, RESULTS_DIR
from src.data.loader import load_all
from src.utils import load_json

FIGURES_DIR = ARTIFACTS_DIR / "figures"
DPI = 300
SEEDS = list(DEFAULT_SEEDS)
LABELS_ORDER = ["No Fit (0)", "Potential Fit (1)", "Good Fit (2)"]

# Phong cách in ấn: chữ Times New Roman như thân bài, bỏ viền trên/phải, lưới nhạt; tiêu đề hình đặt ở chú thích Word
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.unicode_minus": False, "axes.formatter.use_locale": False,
})
# Bảng màu thân thiện người mù màu (Okabe–Ito), giữ thứ tự cố định giữa các hình
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
from matplotlib.ticker import FuncFormatter
VI_FMT = lambda d: FuncFormatter(lambda v, _: (f"{v:,.{d}f}").replace(",", " ").replace(".", ",").replace(" ", "."))


def fmt_vi(val: float, decimals: int = 0) -> str:
    if decimals == 0:
        return f"{int(round(val)):,}".replace(",", ".")
    return f"{val:.{decimals}f}".replace(".", ",")


def plot_fig_4_1(out_dir: Path) -> Path:
    df = load_all()
    stats = load_json(RESULTS_DIR / "data_stats.json")["dataset"]
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_EMBEDDING_MODEL)

    counts = [int((df["label"] == i).sum()) for i in (0, 1, 2)]
    assert counts == [stats["labels"]["No Fit"], stats["labels"]["Potential Fit"], stats["labels"]["Good Fit"]]
    assert sum(counts) == 8000

    cvs = df.drop_duplicates("resume_text")["resume_text"].tolist()
    jds = df.drop_duplicates("job_description_text")["job_description_text"].tolist()
    cv_tokens = np.array([len(tokenizer.encode(t, add_special_tokens=False)) for t in cvs])
    jd_tokens = np.array([len(tokenizer.encode(t, add_special_tokens=False)) for t in jds])
    assert len(cv_tokens) == stats["n_cv_texts"] and len(jd_tokens) == stats["n_jd"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    colors = [OI[0], OI[1], OI[2]]
    bars = ax1.bar(LABELS_ORDER, counts, color=colors, width=0.55, edgecolor="#333333", linewidth=0.6)
    ax1.grid(axis="x", visible=False)
    ax1.yaxis.set_major_formatter(VI_FMT(0))
    ax1.set_title("(a) Phân bố nhãn trên 8.000 cặp", loc="left")
    ax1.set_ylabel("Số cặp")
    ax1.set_ylim(0, 4800)
    for bar, cnt in zip(bars, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 100,
            f"{fmt_vi(cnt)}\n({fmt_vi(cnt / 80, 1)}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
        )

    bp = ax2.boxplot(
        [cv_tokens, jd_tokens],
        tick_labels=[f"CV ({len(cv_tokens)})", f"JD ({len(jd_tokens)})"],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35, "markeredgecolor": "#555555"},
        medianprops={"color": "#111111", "linewidth": 1.8}, widths=0.45,
    )
    for patch, col in zip(bp["boxes"], [OI[0], OI[2]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)

    ax2.axhline(MAX_SEQ_LENGTH, color=OI[3], linestyle="--", linewidth=1.4, label=f"Giới hạn {MAX_SEQ_LENGTH} token")
    ax2.set_title("(b) Độ dài văn bản (token của MiniLM)", loc="left")
    ax2.grid(axis="x", visible=False)
    ax2.yaxis.set_major_formatter(VI_FMT(0))
    ax2.set_ylabel("Số token")
    ax2.set_ylim(0, max(int(cv_tokens.max()), int(jd_tokens.max())) * 1.08)
    ax2.legend(loc="upper right")

    cv_over = (cv_tokens > MAX_SEQ_LENGTH).mean() * 100
    jd_over = (jd_tokens > MAX_SEQ_LENGTH).mean() * 100
    ax2.text(
        0.40,
        0.70,
        f"CV: TB {fmt_vi(cv_tokens.mean())}, TV {fmt_vi(np.median(cv_tokens))}, >256: {fmt_vi(cv_over, 1)}%\n"
        f"JD: TB {fmt_vi(jd_tokens.mean())}, TV {fmt_vi(np.median(jd_tokens))}, >256: {fmt_vi(jd_over, 1)}%",
        transform=ax2.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )

    fig.tight_layout()
    out_path = out_dir / "fig_4_1_data_distribution.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig_4_2(out_dir: Path) -> Path:
    tables = load_json(RESULTS_DIR / "thesis_tables.json")
    t45, t46, t48 = tables["table_4_5"], tables["table_4_6"], tables["table_4_8"]
    assert abs(t46["M4"]["macro_f1"]["mean"] - t48["M4"]["macro_f1"]["mean"]) < 1e-9
    assert abs(t46["M4"]["qwk"]["mean"] - t48["M4"]["qwk"]["mean"]) < 1e-9

    specs = [
        ("M1\n(Từ khóa)", t45["M1"]),
        ("M2\n(TF-IDF)", t45["M2"]),
        ("M3a\n(Cắt 256)", t45["M3a"]),
        ("M3b\n(Chia đoạn)", t45["M3b"]),
        ("M4\n(Kết hợp)", t46["M4"]),
        ("M5\n(Tinh chỉnh)", t48["M5"]),
    ]
    names = [s[0] for s in specs]
    f1_means = [s[1]["macro_f1"]["mean"] for s in specs]
    f1_sds = [s[1]["macro_f1"]["sd"] for s in specs]
    qwk_means = [s[1]["qwk"]["mean"] for s in specs]
    qwk_sds = [s[1]["qwk"]["sd"] for s in specs]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.6))
    b1 = ax.bar(x - w / 2, f1_means, w, yerr=f1_sds, capsize=4, label="Macro-F1", color=OI[0], edgecolor="#333333", linewidth=0.6, error_kw={"elinewidth": 1, "ecolor": "#333333"})
    b2 = ax.bar(x + w / 2, qwk_means, w, yerr=qwk_sds, capsize=4, label="QWK", color=OI[1], edgecolor="#333333", linewidth=0.6, error_kw={"elinewidth": 1, "ecolor": "#333333"})

    for bar, mean, sd in zip(b1, f1_means, f1_sds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + sd + 0.012, fmt_vi(mean, 3), ha="center", va="bottom", fontsize=9.5)
    for bar, mean, sd in zip(b2, qwk_means, qwk_sds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + sd + 0.012, fmt_vi(mean, 3), ha="center", va="bottom", fontsize=9.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Giá trị (trung bình ± độ lệch chuẩn, 5 seed)")
    ax.yaxis.set_major_formatter(VI_FMT(1))
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 0.54)
    ax.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out_path = out_dir / "fig_4_2_model_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig_4_3(out_dir: Path) -> Path:
    mats = {"M2 (TF-IDF)": np.zeros((3, 3), dtype=int), "M4 (Kết hợp)": np.zeros((3, 3), dtype=int), "M5 (Tinh chỉnh)": np.zeros((3, 3), dtype=int)}
    for seed in SEEDS:
        s_dir = RESULTS_DIR / "jd" / f"seed{seed}"
        e2 = load_json(s_dir / "e2.json")
        e4 = load_json(s_dir / "e4.json")
        e5 = load_json(s_dir / "e5.json")
        mats["M2 (TF-IDF)"] += np.asarray(e2["metrics"]["confusion"], dtype=int)
        mats["M4 (Kết hợp)"] += np.asarray(next(r for r in e4["results"] if r["code"] == "M4")["confusion"], dtype=int)
        mats["M5 (Tinh chỉnh)"] += np.asarray(next(r for r in e5["results"] if r["code"] == "M5")["confusion"], dtype=int)

    row_sums = None
    for name, mat in mats.items():
        assert int(mat.sum()) == 6029, f"{name} tổng != 6029"
        cur_rows = mat.sum(axis=1).tolist()
        row_sums = cur_rows if row_sums is None else row_sums
        assert cur_rows == row_sums, f"{name} tổng từng hàng lệch giữa các mô hình"

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    short_labels = ["No Fit\n(0)", "Potential\n(1)", "Good Fit\n(2)"]
    for ax, (title, mat) in zip(axes, mats.items()):
        row_pct = mat / mat.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=75)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(short_labels)
        ax.set_yticklabels(short_labels)
        ax.set_xlabel("Nhãn dự đoán")
        if ax is axes[0]:
            ax.set_ylabel("Nhãn thật")
        ax.set_title(f"({'abc'[list(mats).index(title)]}) {title}", loc="left")
        for i in range(3):
            for j in range(3):
                val, pct = mat[i, j], row_pct[i, j]
                color = "white" if pct > 42 else "black"
                ax.text(j, i, f"{fmt_vi(val)}\n({fmt_vi(pct, 1)}%)", ha="center", va="center", color=color, fontsize=10.5)

    fig.tight_layout()
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("% theo hàng (nhãn thật)")
    out_path = out_dir / "fig_4_3_confusion_matrices.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig_4_4(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    palette = OI[:5]

    for seed, color in zip(SEEDS, palette):
        tl = load_json(ARTIFACTS_DIR / "models" / "e5_finetuned" / "jd" / f"seed{seed}" / "train_log.json")
        hist = tl["log_history"]
        train_pts = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
        eval_pts = [(h["epoch"], h["eval_val_spearman_cosine"]) for h in hist if "eval_val_spearman_cosine" in h]
        best_ep, best_sp = max(eval_pts, key=lambda x: x[1])
        stop_ep = int(round(eval_pts[-1][0]))

        ax1.plot([p[0] for p in train_pts], [p[1] for p in train_pts], color=color, linewidth=1.4, label=f"Seed {seed} ({fmt_vi(tl['train_seconds'])} s)")
        ax2.plot([p[0] for p in eval_pts], [p[1] for p in eval_pts], marker="o", color=color, linewidth=1.7,
                 label=f"Seed {seed}: tốt nhất ep {int(round(best_ep))}, dừng ep {stop_ep}")
        ax2.scatter([best_ep], [best_sp], marker="*", s=140, color=color, edgecolor="black", zorder=5)

    ax1.set_title("(a) Mất mát huấn luyện (CosineSimilarityLoss)", loc="left")
    ax1.yaxis.set_major_formatter(VI_FMT(2))
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mất mát")
    ax1.legend(loc="upper right")

    ax2.set_title("(b) Spearman trên tập kiểm định (dừng sớm sau 2 epoch)", loc="left")
    ax2.yaxis.set_major_formatter(VI_FMT(2))
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Hệ số Spearman")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_ylim(0.0, 0.6)
    ax2.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout()
    out_path = out_dir / "fig_4_4_m5_training.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Vẽ 4 hình minh họa Chương 4.")
    parser.parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig_4_1(FIGURES_DIR),
        plot_fig_4_2(FIGURES_DIR),
        plot_fig_4_3(FIGURES_DIR),
        plot_fig_4_4(FIGURES_DIR),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000, f"File hình không hợp lệ: {p}"
        print(f"Đã lưu: {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
