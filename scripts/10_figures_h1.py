import argparse
import math
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--monthly-csv", default=str(config.RESULTS_DIR / "h1_monthly.csv"))
parser.add_argument("--out-dir", default=str(config.REPO_ROOT / "figures" / "revised" / "h1"))
args = parser.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

COLORS = {"chernobyl": "#2B5C8F", "dubrovnik": "#E07A5F"}
CASE_TITLES = {"chernobyl": "Чорнобиль", "dubrovnik": "Дубровнік"}
LOCAL_LABELS = {"chernobyl": "локальна (ukraine)", "dubrovnik": "локальна (croatia)"}
MONTH_LABELS = {"03": "бер", "04": "кві", "05": "тра", "06": "чер", "07": "лип", "08": "сер", "09": "вер", "10": "жов"}
Z = NormalDist().inv_cdf((1 + config.CONFIDENCE_LEVEL) / 2)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "axes.edgecolor": "#BBBBBB",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

POSITIONS = {}
for index, month in enumerate(config.BASELINE_MONTHS):
    POSITIONS[month] = index
offset = len(config.BASELINE_MONTHS) + 1
for index, month in enumerate(config.PRE_PREMIERE_MONTHS + config.POST_PREMIERE_MONTHS):
    POSITIONS[month] = offset + index
PREMIERE_X = POSITIONS[config.POST_PREMIERE_MONTHS[0]] - 0.5
GAP_X = len(config.BASELINE_MONTHS)


def wilson(successes, total):
    p = successes / total
    denominator = 1 + Z**2 / total
    center = (p + Z**2 / (2 * total)) / denominator
    half = Z * math.sqrt(p * (1 - p) / total + Z**2 / (4 * total**2)) / denominator
    return center - half, center + half


def draw_panel(ax, frame, basis, color, title):
    x_col, n_col = ("mention_authors", "active_authors") if basis == "authors" else ("mention_records", "records")
    frame = frame.set_index("year_month")
    scale = config.PER_UNITS

    baseline = frame.loc[list(config.BASELINE_MONTHS)]
    x_base, n_base = baseline[x_col].sum(), baseline[n_col].sum()
    low_base, high_base = wilson(x_base, n_base)
    ax.axhspan(low_base * scale, high_base * scale, color=color, alpha=0.13, zorder=0)
    ax.axhline(x_base / n_base * scale, color=color, ls=":", lw=1.6, zorder=1)
    ax.axvspan(GAP_X - 0.5, GAP_X + 0.5, color="#F1F1F1", zorder=0)

    for months in (config.BASELINE_MONTHS, config.PRE_PREMIERE_MONTHS + config.POST_PREMIERE_MONTHS):
        xs, rates, lows, highs = [], [], [], []
        for month in months:
            x, n = frame.loc[month, x_col], frame.loc[month, n_col]
            low, high = wilson(x, n)
            xs.append(POSITIONS[month])
            rates.append(x / n * scale)
            lows.append(low * scale)
            highs.append(high * scale)
        ax.errorbar(
            xs,
            rates,
            yerr=[[r - l for r, l in zip(rates, lows)], [h - r for r, h in zip(rates, highs)]],
            fmt="-o",
            color=color,
            lw=2.6,
            ms=6,
            capsize=3,
            zorder=3,
        )

    ax.axvline(PREMIERE_X, color="#C0392B", ls="--", lw=1.8, zorder=2)
    ax.set_xticks(list(POSITIONS.values()))
    ax.set_xticklabels([MONTH_LABELS[month[5:]] if month[5:] in MONTH_LABELS else month[5:] for month in POSITIONS])
    ax.text(2.5, -0.17, "2018", transform=ax.get_xaxis_transform(), ha="center", fontsize=14, fontweight="bold")
    ax.text(10.5, -0.17, "2019", transform=ax.get_xaxis_transform(), ha="center", fontsize=14, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.6, 14.6)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color="#E6E6E6", lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


BASIS_LABELS = {
    "authors": "автори, що згадують, на 10 000 активних",
    "records": "згадок на 10 000 записів",
}

table = pd.read_csv(args.monthly_csv)
table = table[table.pattern == "main"]


def subset(case, population):
    return table[(table.case == case) & (table.population == population)]


fig, axes = plt.subplots(1, 2, figsize=(17, 6.6))
for ax, case in zip(axes, ("chernobyl", "dubrovnik")):
    draw_panel(ax, subset(case, "tourism"), "authors", COLORS[case], CASE_TITLES[case])
    ax.set_ylabel(BASIS_LABELS["authors"])
fig.suptitle("Туристичні спільноти (travel, solotravel, roadtrip): частка авторів, що згадують тему", fontsize=19, fontweight="bold", x=0.01, ha="left")
fig.text(0.01, -0.02, "Смуга: 95% інтервал для бази травень–жовтень 2018. Пунктир: прем'єра «Чорнобиля» (6 травня 2019).", fontsize=12, color="#555555")
fig.tight_layout()
fig.savefig(out_dir / "h1_primary_tourism_authors.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

for case in ("chernobyl", "dubrovnik"):
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    for row, (population, label) in enumerate([("tourism", "туристичні"), ("local", LOCAL_LABELS[case])]):
        for column, basis in enumerate(("authors", "records")):
            ax = axes[row][column]
            draw_panel(ax, subset(case, population), basis, COLORS[case], f"{label}: {'автори' if basis == 'authors' else 'записи'}")
            ax.set_ylabel(BASIS_LABELS[basis])
    fig.suptitle(f"{CASE_TITLES[case]}: чотири перевірки (популяція × міра)", fontsize=20, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / f"h1_grid_{case}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

OVERLAY_MONTHS = ("03", "04", "05", "06", "07", "08", "09", "10")
OVERLAY_X = {month: index for index, month in enumerate(OVERLAY_MONTHS)}
LAST_YEAR_COLOR = "#8D99AE"
OVERLAY_EVENTS = {
    "chernobyl": [(1.5 + 5 / 31, "прем'єра «Чорнобиля»\n6 травня 2019", "left")],
    "dubrovnik": [
        (0.5 + 13 / 30, "старт останнього\nсезону GoT\n14 квітня", "right"),
        (1.5 + 18 / 31, "фінал GoT\n19 травня", "left"),
    ],
}


def draw_overlay(case):
    frame = subset(case, "tourism").set_index("year_month")
    color = COLORS[case]
    scale = config.PER_UNITS
    fig, ax = plt.subplots(figsize=(13.333, 7.5))
    for year, line_color, shift, label, width in [
        ("2018", LAST_YEAR_COLOR, -0.07, "2018", 2.6),
        ("2019", color, 0.07, "2019", 3.2),
    ]:
        xs, rates, lows, highs = [], [], [], []
        for month in OVERLAY_MONTHS:
            key = f"{year}-{month}"
            if key not in frame.index:
                continue
            x, n = frame.loc[key, "mention_authors"], frame.loc[key, "active_authors"]
            low, high = wilson(x, n)
            xs.append(OVERLAY_X[month] + shift)
            rates.append(x / n * scale)
            lows.append(low * scale)
            highs.append(high * scale)
        ax.errorbar(
            xs,
            rates,
            yerr=[[r - l for r, l in zip(rates, lows)], [h - r for r, h in zip(rates, highs)]],
            fmt="-o",
            color=line_color,
            lw=width,
            ms=8,
            capsize=4,
            label=label,
            zorder=3,
        )
    for event_x, event_label, align in OVERLAY_EVENTS[case]:
        ax.axvline(event_x, color="#C0392B", ls="--", lw=1.8, zorder=2)
        offset_x = 0.05 if align == "left" else -0.05
        ax.text(event_x + offset_x, 0.97, event_label, transform=ax.get_xaxis_transform(), ha=align, va="top", fontsize=13, color="#C0392B")
    ax.text(0.1, 0.03, "у 2018 даних\nза ці місяці немає", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=12, color="#888888")
    ax.set_xticks(list(OVERLAY_X.values()))
    ax.set_xticklabels([MONTH_LABELS[month] for month in OVERLAY_MONTHS])
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(BASIS_LABELS["authors"])
    ax.set_title(f"{CASE_TITLES[case]}: 2019 проти 2018, туристичні спільноти", loc="left", fontsize=22)
    ax.legend(loc="upper right", frameon=False, fontsize=16)
    ax.grid(axis="y", color="#E6E6E6", lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, -0.02, "Вертикальні лінії: 95% інтервал (Вілсон). Спільноти: travel, solotravel, roadtrip.", fontsize=12, color="#555555")
    fig.tight_layout()
    fig.savefig(out_dir / f"h1_overlay_{case}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


for case in ("chernobyl", "dubrovnik"):
    draw_overlay(case)

print(f"Saved figures to {out_dir}")
