import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})

MODELS = ["VIX_rule", "PCA_only", "EVT_only", "PCA_EVT", "VIX_PCA", "VIX_EVT", "VIX_PCA_EVT"]
LABELS = {
    "VIX_rule": "VIX rule",
    "PCA_only": "PCA only",
    "EVT_only": "EVT only",
    "PCA_EVT": "PCA + EVT",
    "VIX_PCA": "VIX + PCA",
    "VIX_EVT": "VIX + EVT",
    "VIX_PCA_EVT": "VIX + PCA + EVT",
}
COLORS = {
    "VIX_rule": "#4c4c4c",
    "PCA_only": "#1f77b4",
    "EVT_only": "#ff7f0e",
    "PCA_EVT": "#2ca02c",
    "VIX_PCA": "#9467bd",
    "VIX_EVT": "#d62728",
    "VIX_PCA_EVT": "#111111",
}


def load():
    roll = pd.read_csv("results/walkforward_predictions.csv", parse_dates=["date"])
    split = pd.read_csv("results/split_predictions.csv", parse_dates=["date"])
    roll_m = pd.read_csv("results/walkforward_metrics.csv")
    split_m = pd.read_csv("results/split_metrics.csv")
    by_year = pd.read_csv("results/walkforward_by_year.csv")
    pivot = pd.read_csv("results/period_skill_pivot.csv")
    return roll, split, roll_m, split_m, by_year, pivot


def metric(m, model, col):
    row = m[m["model"] == model]
    return float(row[col].iloc[0]) if len(row) else np.nan


def timelines(df, metrics, title, path, freq_years=4):
    fig, axes = plt.subplots(4, 2, figsize=(18, 12), sharex=True)
    axes = axes.flatten()
    for ax, model in zip(axes, MODELS):
        alarm = df[f"{model}_alarm"].to_numpy()
        ax.fill_between(df["date"], 0, 1, where=alarm == 1, color="lightgrey", step="mid")
        for day in df.loc[df["E"] == 1, "date"]:
            ax.axvline(day, color="red", linewidth=0.5)
        ax.set_yticks([])
        ax.set_ylim(-0.05, 1.05)
        skill = metric(metrics, model, "skill")
        warned = metric(metrics, model, "episodes_warned")
        episodes = metric(metrics, model, "episodes")
        ax.set_title(f"{LABELS[model]}  |  skill {skill:.2f}  |  episodes {warned:.0f}/{episodes:.0f}")
        ax.xaxis.set_major_locator(mdates.YearLocator(freq_years))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].axis("off")
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def skill_bars(roll_m, split_m):
    x = np.arange(len(MODELS))
    width = 0.38
    rs = [metric(roll_m, m, "skill") for m in MODELS]
    ss = [metric(split_m, m, "skill") for m in MODELS]

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width / 2, rs, width, label="Rolling 1998–2025", color="#4c72b0")
    b2 = ax.bar(x + width / 2, ss, width, label="Split 20/80 (2019–2025)", color="#dd8452")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    ax.set_ylim(0, max(max(rs), max(ss)) * 1.15)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=15)
    ax.set_ylabel("Skill = hit − false alarm")
    ax.set_title("Skill: rolling walk-forward vs 80/20 split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/skill_comparison.png", bbox_inches="tight")
    plt.close(fig)


def hit_fa_scatter(roll_m, split_m):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, m, title in zip(axes, [split_m, roll_m], ["Split 20/80 (2019–2025)", "Rolling 1998–2025"]):
        for i, model in enumerate(MODELS):
            h = metric(m, model, "hit")
            f = metric(m, model, "false_alarm")
            jx = (i - 3) * 0.004
            jy = ((i % 3) - 1) * 0.004
            ax.scatter(f + jx, h + jy, s=120, color=COLORS[model], label=LABELS[model],
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
        ax.set_xlim(0, 0.75)
        ax.set_ylim(0, 0.85)
        ax.set_xlabel("False-alarm rate")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Hit rate")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Hit rate vs false-alarm rate", fontsize=14)
    fig.text(0.5, 0.005, "Overlapping points are identical alarms; jittered slightly for visibility.",
             ha="center", fontsize=8, color="grey")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig("figures/hit_vs_false_alarm.png", bbox_inches="tight")
    plt.close(fig)


def heatmap(data, row_labels, col_labels, path, title, vmin=-0.5, vmax=0.5, fontsize=7):
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(col_labels) + 4), 0.55 * len(row_labels) + 2.5))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgrey")
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=fontsize,
                        color="white" if abs(v) > 0.3 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Skill")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def per_year(by_year):
    piv = by_year.pivot(index="model", columns="year", values="skill").reindex(MODELS)
    heatmap(piv.to_numpy(), [LABELS[m] for m in MODELS], [str(int(c)) for c in piv.columns],
            "figures/per_year_heatmap.png", "Skill by year — rolling walk-forward", fontsize=5)


def era_heatmap(pivot):
    cols = ["1998-2004", "2005-2011", "2012-2018", "2019-2025", "full"]
    p = pivot.set_index("model").reindex(MODELS)[cols]
    heatmap(p.to_numpy(), [LABELS[m] for m in MODELS], cols,
            "figures/era_skill_heatmap.png", "Skill by era — rolling walk-forward", fontsize=8)


def rolling_lines(pivot):
    cols = ["1998-2007", "2001-2010", "2004-2013", "2007-2016", "2010-2019", "2013-2022", "2016-2025"]
    p = pivot.set_index("model").reindex(MODELS)[cols]
    fig, ax = plt.subplots(figsize=(14, 6))
    for model in MODELS:
        ax.plot(cols, p.loc[model].to_numpy(), marker="o", linewidth=2, label=LABELS[model], color=COLORS[model])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Skill")
    ax.set_title("Skill across rolling 10-year windows")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig("figures/rolling_window_lines.png", bbox_inches="tight")
    plt.close(fig)


def alarm_precision(roll_m, split_m):
    x = np.arange(len(MODELS))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True)
    for ax, m, title in zip(axes, [split_m, roll_m], ["Split 20/80", "Rolling 1998–2025"]):
        ax.bar(x - width / 2, [metric(m, k, "alarm_rate") for k in MODELS], width, label="Alarm rate", color="#8172b3")
        ax.bar(x + width / 2, [metric(m, k, "precision") for k in MODELS], width, label="Precision", color="#55a868")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[k] for k in MODELS], rotation=15)
        ax.set_ylim(0, 0.8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Rate")
    fig.suptitle("Alarm rate and precision", fontsize=14)
    fig.tight_layout()
    fig.savefig("figures/alarm_rate_precision.png", bbox_inches="tight")
    plt.close(fig)


def episodes(roll_m, split_m):
    x = np.arange(len(MODELS))
    width = 0.38
    rs = [metric(roll_m, k, "episodes_warned") / metric(roll_m, k, "episodes") for k in MODELS]
    ss = [metric(split_m, k, "episodes_warned") / metric(split_m, k, "episodes") for k in MODELS]
    rn = [f"{metric(roll_m, k, 'episodes_warned'):.0f}/{metric(roll_m, k, 'episodes'):.0f}" for k in MODELS]
    sn = [f"{metric(split_m, k, 'episodes_warned'):.0f}/{metric(split_m, k, 'episodes'):.0f}" for k in MODELS]

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width / 2, rs, width, label="Rolling 1998–2025", color="#4c72b0")
    b2 = ax.bar(x + width / 2, ss, width, label="Split 20/80", color="#dd8452")
    for bars, names in ((b1, rn), (b2, sn)):
        for b, n in zip(bars, names):
            ax.annotate(n, (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in MODELS], rotation=15)
    ax.set_ylabel("Share of episodes warned")
    ax.set_ylim(0, 1.05)
    ax.set_title("Episode warnings (alarm in the 20 days before an episode)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/episodes_warned.png", bbox_inches="tight")
    plt.close(fig)


def market_context(roll, split):
    prices = pd.read_csv("../data/prices_adj_close_v2.csv", parse_dates=["date"]).set_index("date")
    spx = prices["^GSPC"]
    extreme = roll.loc[roll["E"] == 1, "date"]

    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    for ax, start, title in zip(axes, [None, "2019-01-01"],
                                ["S&P 500 and extreme days (full history)",
                                 "S&P 500, extreme days and VIX+PCA+EVT alarms (recent)"]):
        s = spx.loc[start:] if start else spx
        ax.plot(s.index, s.to_numpy(), color="black", linewidth=1)
        ax.set_yscale("log")
        for day in extreme:
            if day >= s.index.min():
                ax.axvline(day, color="red", linewidth=0.5, alpha=0.6)
        if start:
            q = split
            ax.fill_between(q["date"], s.min(), s.max(), where=q["VIX_PCA_EVT_alarm"] == 1,
                            color="tab:blue", alpha=0.12, step="mid")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig("figures/market_context.png", bbox_inches="tight")
    plt.close(fig)


def main():
    roll, split, roll_m, split_m, by_year, pivot = load()

    timelines(roll, roll_m, "Rolling walk-forward 1998–2025 — all models",
              "figures/rolling_timelines_all.png", freq_years=4)
    timelines(split, split_m, "Split test 20/80 (2019–2025) — all models",
              "figures/split_timelines_all.png", freq_years=1)

    skill_bars(roll_m, split_m)
    hit_fa_scatter(roll_m, split_m)
    per_year(by_year)
    era_heatmap(pivot)
    rolling_lines(pivot)
    alarm_precision(roll_m, split_m)
    episodes(roll_m, split_m)
    market_context(roll, split)

    print("figures written to figures/")


if __name__ == "__main__":
    main()
