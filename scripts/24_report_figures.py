import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as fm
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = R / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1F2733"
MUTED = "#5B6575"
GRID = "#E4E7EC"
GREY = "#B3B9C4"
BLUE = "#4D63C4"
ORANGE = "#DE8A5A"
LIGHTBLUE = "#B7C0E8"
LIGHTOR = "#F0C7AE"

plt.rcParams.update({
    "font.family": ["Times New Roman", "Liberation Serif", "serif"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.fontsize": 8,
        "figure.dpi": 150,
})

M = json.load(open(R / "results/metrics.json"))
MON = ["січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов", "лис", "гру"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def fmt(x, d=2):
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q}".replace(".", ",")


def fig01():
    did = {(r["case"], r["control_group"], r["basis"]): r for r in M["h1_robust"]["did"]}
    rates = {(r["case"], r["measure"]): r for r in M["h3"]["rates"]}
    trends = {(r["query"], r["contrast"]): r for r in M["h4"]["trends"]}
    coh = pd.read_csv(R / "results/h2_cohorts.csv")
    coh = coh[(coh.version == "B_new_authors") & (coh.outcome == "tourism_any") & (coh.horizon_days == 60)].set_index(["cohort", "control"])
    plc = pd.read_csv(R / "results/h3_placebo_2018_ratios.csv").set_index("analysis").loc["calendar_jun_aug_2019"]
    brk = M["h4"]["dazv_growth_break"]["results"]["main_may_oct"]["break_2019"]
    cty = M["h4"]["dubrovnik_county_vs_croatia"]["arrivals_2019_vs_2018"]["may_oct"]

    def rt(r):
        return r["ratio"], r["ci_adjusted_low"], r["ci_adjusted_high"]

    def dd(r):
        return r["did_ratio"], r["did_ci_adjusted_low"], r["did_ci_adjusted_high"]

    def mh(r):
        return r.rr_mh, r.rr_mh_low, r.rr_mh_high

    rows = [
        ("H1 Увага", "Reddit: згадки Чорнобиля, 2019 / 2018", *rt(rates[("chernobyl", "any_mention")]), BLUE),
        ("H1 Увага", "Те саме відносно Центральної Європи", *dd(did[("chernobyl", "cee", "authors")]), BLUE),
        ("H1 Увага", "Те саме відносно Львова й Одеси", *dd(did[("chernobyl", "ukraine", "authors")]), BLUE),
        ("H1 Увага", "Google Trends «chernobyl tour»", *(lambda r: (r["ratio"], r["ci_low"], r["ci_high"]))(trends[("chernobyl_tour", "post_vs_baseline")]), BLUE),
        ("H1 Увага", "Reddit: згадки Дубровника", *rt(rates[("dubrovnik", "any_mention")]), ORANGE),
        ("H2 Намір", "Автори з туристичною згадкою Чорнобиля", *rt(rates[("chernobyl", "tourism")]), BLUE),
        ("H3 Перехід", "Нові фанати «Чорнобиля» проти кіноглядачів", *mh(coh.loc[("chernobyl_show", "control_may")]), BLUE),
        ("H3 Перехід", "Нові фанати «Гри престолів» проти кіноглядачів", *mh(coh.loc[("got", "control_apr")]), ORANGE),
        ("H3 Перехід", "«Гра престолів»: 2019 / 2018 (плацебо)", plc.rr_ratio_2019_over_2018, plc.low, plc.high, ORANGE),
        ("H4 Поведінка", "Зона: ріст після прем'єри ÷ ріст до", brk["post_over_pre_growth"], brk["ci_low"], brk["ci_high"], BLUE),
        ("H4 Поведінка", "Дубровницька жупанія ÷ уся Хорватія", *cty, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 4.9))
    y = np.arange(len(rows))[::-1].astype(float)
    gaps = {"H2 Намір": 1.0, "H3 Перехід": 2.0, "H4 Поведінка": 3.0}
    for i, r in enumerate(rows):
        y[i] -= gaps.get(r[0], 0)
    ax.axvline(1, color=INK, lw=0.8)
    for yi, (g, lab, e, lo, hi, c) in zip(y, rows):
        sig = lo > 1 or hi < 1
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(e, yi, "o", ms=6.5, color=c if sig else "white", mec=c, mew=1.6, zorder=3)
        ax.text(7.6, yi, f"×{fmt(e)}  ({fmt(lo)}–{fmt(hi)})", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.38, 7.5)
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 5])
    ax.set_xticklabels(["0,5", "0,75", "1", "1,5", "2", "3", "5"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Відношення (логарифмічна шкала), 95% довірчий інтервал")
    seen = {}
    for yi, r in zip(y, rows):
        seen.setdefault(r[0], []).append(yi)
    for g, ys in seen.items():
        ax.text(0.40, max(ys) + 0.62, g, ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(0.97, y.min() - 0.75, "← менше", fontsize=7.5, color=MUTED, ha="right")
    ax.text(1.03, y.min() - 0.75, "більше →", fontsize=7.5, color=MUTED)
    ax.plot([], [], "o", color=BLUE, label="Чорнобиль")
    ax.plot([], [], "o", color=ORANGE, label="Дубровник / «Гра престолів»")
    ax.plot([], [], "o", color="white", mec=MUTED, label="порожня точка: інтервал містить 1")
    ax.legend(loc="upper center", bbox_to_anchor=(0.2, -0.13), ncol=3, fontsize=7.5)
    ax.set_ylim(y.min() - 1.0, y[0] + 1.1)
    save(fig, "fig02_chain")


def fig02():
    fig = plt.figure(figsize=(7.2, 2.9))
    ax = fig.add_axes([0.05, 0.47, 0.93, 0.47])
    months = pd.period_range("2018-01", "2019-12", freq="M")
    x = {p: i for i, p in enumerate(months)}

    def span(a, b, yy, c, lab, h=0.5, alpha=1):
        s, e = x[pd.Period(a, "M")], x[pd.Period(b, "M")] + 1
        ax.add_patch(plt.Rectangle((s, yy - h / 2), e - s, h, color=c, alpha=alpha, lw=0))
        ax.text(s + 0.15, yy, lab, va="center", ha="left", fontsize=7.5, color="white" if alpha == 1 else INK)

    span("2018-05", "2018-10", 2, GREY, "Reddit: база, тра–жов 2018")
    span("2019-03", "2019-04", 2, "#6B7383", "бер–кві")
    span("2019-05", "2019-10", 2, INK, "    Reddit: після, тра–жов 2019")
    ax.text(x[pd.Period("2018-11", "M")] + 2, 2, "немає даних Reddit", va="center", ha="center", fontsize=7, color=MUTED, style="italic")
    span("2018-01", "2019-12", 1, LIGHTBLUE, "Google Trends (тижні) · ДАЗВ і ДЗС (місяці, з 2017) · Вікіпедія (дні, з 2015)", alpha=0.55)
    g8 = (pd.Timestamp("2019-04-14"), pd.Timestamp("2019-05-19"))
    def xf(ts):
        p = pd.Period(ts, "M")
        return x[p] + (ts.day - 1) / ts.days_in_month
    ax.add_patch(plt.Rectangle((xf(g8[0]), 0.15), xf(g8[1]) - xf(g8[0]), 2.5, color=ORANGE, alpha=0.18, lw=0))
    ax.axvline(xf(pd.Timestamp("2019-05-06")), color=BLUE, lw=1.4, ymin=0.05, ymax=0.97)
    ax.text(xf(g8[0]) - 0.1, 2.72, "8-й сезон «Гри престолів»\n14.04–19.05", ha="right", va="bottom", fontsize=7.5, color=ORANGE)
    ax.text(xf(pd.Timestamp("2019-05-06")) + 0.15, 2.72, "«Чорнобиль»\n06.05.2019", ha="left", va="bottom", fontsize=7.5, color=BLUE)
    ax.set_xlim(0, len(months))
    ax.set_ylim(0.4, 3.4)
    ax.set_yticks([])
    ax.set_xticks([i + 0.5 for i in range(len(months))])
    ax.set_xticklabels([(f"січ\n{p.year}" if p.month == 1 else MON[p.month - 1]) if p.month in (1, 4, 7, 10) else "" for p in months], fontsize=7)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax2 = fig.add_axes([0.05, 0.02, 0.93, 0.17])
    g = M["dataset"]["group_share_pct"]
    names = {"general_media": "кіно й ТБ", "general_regional": "Європа", "fandom_specific": "фандоми",
             "travel": "туристичні", "destination_regional": "локальні"}
    cols = {"general_media": "#D3D8DF", "general_regional": "#E6E9EE", "fandom_specific": LIGHTBLUE,
            "travel": INK, "destination_regional": "#6B7383"}
    left = 0
    for k in ["general_media", "general_regional", "fandom_specific", "travel", "destination_regional"]:
        v = g[k]
        ax2.barh(0, v, left=left, color=cols[k], height=0.6, edgecolor="white", lw=1.5)
        t = f"{names[k]} {fmt(v, 1)}%"
        if v > 9:
            ax2.text(left + 1, 0, t, va="center", fontsize=7.5, color=INK)
        left += v
    ax2.text(100, 0.62, "туристичні 5,1% · локальні 3,1%", ha="right", va="bottom", fontsize=7.5, color=INK)
    ax2.set_xlim(0, 100)
    ax2.axis("off")
    ax2.text(0, 0.62, "16 229 060 записів за групами спільнот", ha="left", va="bottom", fontsize=7.5, color=MUTED)
    save(fig, "fig01_design")


def fig03():
    d = pd.read_csv(R / "results/h1_monthly.csv")
    d = d[(d.population == "tourism") & (d.pattern == "main")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for ax, case, col, title in [(axes[0], "chernobyl", BLUE, "Чорнобиль"), (axes[1], "dubrovnik", ORANGE, "Дубровник")]:
        s = d[d.case == case].copy()
        s["m"] = s.year_month.str[5:].astype(int)
        s["y"] = s.year_month.str[:4]
        a = s[s.y == "2018"]
        b = s[s.y == "2019"]
        ax.plot(a.m, a.rate_authors_per_10k, color=GREY, lw=1.8, marker="o", ms=3.5)
        ax.plot(b.m, b.rate_authors_per_10k, color=col, lw=2.2, marker="o", ms=4)
        ax.text(a.m.iloc[-1] + 0.15, a.rate_authors_per_10k.iloc[-1], "2018", color=MUTED, fontsize=8, va="center")
        ax.text(b.m.iloc[-1] + 0.15, b.rate_authors_per_10k.iloc[-1], "2019", color=col, fontsize=8, va="center", fontweight="bold")
        ax.set_xticks(range(3, 11))
        ax.set_xticklabels(MON[2:10])
        ax.set_xlim(2.6, 10.9)
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

    axes[0].set_ylabel("авторів зі згадкою на 10 тис.\nактивних авторів туристичних спільнот")
    axes[1].set_ylabel("на 10 тис. активних авторів")
    fig.subplots_adjust(wspace=0.32)
    axes[0].axvline(5 + 5 / 31, color=BLUE, lw=0.9, ls=(0, (3, 2)))
    axes[0].annotate("пік у червні: 40 авторів\n(20,6 на 10 тис.)", xy=(6, 20.6), xytext=(7.0, 19.5), fontsize=7.5, color=INK,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    axes[0].text(5.25, 1.3, "прем'єра", fontsize=7.5, color=BLUE)
    axes[0].text(2.75, 17.5, "бер–кві 2019:\nуже вище, ніж\nтра–жов 2018", fontsize=7, color=MUTED)
    axes[1].axvspan(4 + 13 / 30, 5 + 19 / 31, color=ORANGE, alpha=0.12, lw=0)
    axes[1].text(4.5, 5, "8-й сезон", fontsize=7.5, color=ORANGE)
    save(fig, "fig03_h1_reddit")


def fig04():
    d = pd.read_csv(R / "results/h1_robust_destinations.csv")
    d = d[d.basis == "authors"].set_index("flag")
    rows = [("Чорнобиль", "chernobyl_main", BLUE), ("Київ", "spill_chernobyl_kyiv", MUTED),
            ("Львів", "ctrl_chernobyl_ukraine_lviv", INK), ("Одеса", "ctrl_chernobyl_ukraine_odesa", INK),
            ("Краків", "ctrl_chernobyl_cee_krakow", GREY), ("Прага", "ctrl_chernobyl_cee_prague", GREY),
            ("Будапешт", "ctrl_chernobyl_cee_budapest", GREY), ("Варшава", "ctrl_chernobyl_cee_warsaw", GREY),
            ("Дубровник", "dubrovnik_main", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(rows))[::-1].astype(float)
    y[2:] -= 0.4
    y[4:8] -= 0.4
    y[8] -= 0.8
    ax.axvline(1, color=INK, lw=0.8)
    for yi, (lab, flag, c) in zip(y, rows):
        r = d.loc[flag]
        ax.plot([r.ci_adjusted_low, r.ci_adjusted_high], [yi, yi], color=c, lw=2)
        ax.plot(r.ratio, yi, "o", color=c, ms=6)
        ax.text(5.6, yi, f"×{fmt(r.ratio)}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 5.5)
    ax.set_xticks([0.5, 1, 2, 3, 5])
    ax.set_xticklabels(["0,5", "1", "2", "3", "5"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Відношення частки авторів зі згадкою, тра–жов 2019 / 2018 (лог. шкала), 95% ДІ")
    ax.text(0.42, y[1], "старт турів", fontsize=7.5, color=MUTED, va="center")
    ax.text(0.42, np.mean(y[2:4]), "контроль:\nЛьвів і Одеса", fontsize=7.5, color=INK, va="center")
    ax.text(0.42, np.mean(y[4:8]), "контроль:\nЦентр. Європа", fontsize=7.5, color=MUTED, va="center")
    save(fig, "fig04_h1_controls")


def read_trends(name):
    t = pd.read_csv(R / f"data/external/trends_2018_2019/{name}.csv", skiprows=2)
    t.columns = ["week", "v"]
    t["week"] = pd.to_datetime(t.week)
    t["v"] = pd.to_numeric(t.v.astype(str).str.replace("<1", "0.5"), errors="coerce")
    return t


def fig05():
    t = read_trends("trends_chernobyl_tour")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for yr, c, lw in [(2018, GREY, 1.6), (2019, BLUE, 2.2)]:
        s = t[t.week.dt.year == yr]
        doy = s.week.dt.day_of_year
        ax.plot(doy, s.v, color=c, lw=lw)
    ax.axvspan(pd.Timestamp("2019-05-01").day_of_year, pd.Timestamp("2019-10-31").day_of_year, color=GRID, alpha=0.5, lw=0)
    ax.axvline(pd.Timestamp("2019-05-06").day_of_year, color=BLUE, lw=0.9, ls=(0, (3, 2)))
    ax.text(pd.Timestamp("2019-05-06").day_of_year - 3, 92, "прем'єра", ha="right", fontsize=7.5, color=BLUE)
    ax.annotate("пік 2 і 9 червня = 100", xy=(pd.Timestamp("2019-06-02").day_of_year, 100), xytext=(200, 88),
                fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.text(300, 40, "травень–жовтень:\n×3,9 (2,2–6,5)", fontsize=8, color=BLUE, fontweight="bold")
    ax.text(70, 22, "2019", color=BLUE, fontsize=8, fontweight="bold")
    ax.text(70, 1.5, "2018", color=MUTED, fontsize=8)
    ticks = [pd.Timestamp(f"2019-{m:02d}-01").day_of_year for m in range(1, 13)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(MON)
    ax.set_xlim(1, 366)
    ax.set_ylim(0, 105)
    ax.set_ylabel("індекс Google Trends\n(100 = пік за 2018–2019)")
    save(fig, "fig05_h1_trends")


def fig06():
    w = pd.read_csv(R / "results/wiki_ratio_2019_daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    sm = w.set_index("date").rolling(7, center=True, min_periods=3).mean()
    for col, c, lab, lw in [("Chernobyl_disaster", BLUE, "стаття про аварію", 2.2),
                            ("Chernobyl_Exclusion_Zone", LIGHTBLUE, "стаття про зону відчуження", 1.8),
                            ("Lviv", GREY, "Львів", 1.4), ("Dubrovnik", ORANGE, "Дубровник", 1.4)]:
        ax.plot(sm.index, sm[col], color=c, lw=lw, label=lab)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["0,5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.axhline(1, color=INK, lw=0.8)
    ax.axvline(pd.Timestamp("2019-05-06"), color=BLUE, lw=0.9, ls=(0, (3, 2)))
    ax.text(pd.Timestamp("2019-05-02"), 70, "прем'єра", ha="right", fontsize=7.5, color=BLUE)
    ax.text(pd.Timestamp("2019-06-12"), 58, "медіана тра–чер: ×43", fontsize=7.5, color=BLUE, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: MON[mdates.num2date(v).month - 1]))
    ax.set_xlim(pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"))
    ax.set_ylim(0.5, 130)
    ax.set_ylabel("перегляди відносно норми\n(1 = як у 2016–2018, лог. шкала)")
    save(fig, "fig06_h1_wiki")


def fig07():
    c = pd.read_csv(R / "results/h3_confusion_agreed_vs_model.csv").set_index("human_agreed")
    order = ["already_visited", "planning_to_visit", "logistics_question", "travel_advice", "unrelated"]
    lab = {"already_visited": "уже був", "planning_to_visit": "планує", "logistics_question": "логістика",
           "travel_advice": "порада", "unrelated": "не про поїздку"}
    c = c.loc[order, order]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    v = c.values
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE])
    ax.imshow(v, cmap=cmap, vmin=0, vmax=25)
    for i in range(5):
        for j in range(5):
            if v[i, j]:
                ax.text(j, i, v[i, j], ha="center", va="center", fontsize=9,
                        color="white" if v[i, j] > 12 else INK, fontweight="bold" if i == j else "normal")
    ax.add_patch(plt.Rectangle((-0.5, 3.5), 4, 1, fill=False, ec=ORANGE, lw=1.8))
    ax.set_xticks(range(5))
    ax.set_xticklabels([lab[o] for o in order], rotation=30, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels([lab[o] for o in order])
    ax.set_xlabel("мітка моделі")
    ax.set_ylabel("узгоджена мітка людей")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(5.0, 4.0, "11 з 19 нетуристичних\nзгадок модель назвала\nтуристичними", fontsize=7.5, color=ORANGE, va="center")
    save(fig, "fig12_h2_confusion")


def fig08():
    e = pd.read_csv(R / "results/h3_estimates.csv").set_index(["case", "period"])
    g = pd.read_csv(R / "results/h3_gold_based_estimates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, case, col, title in [(axes[0], "chernobyl", BLUE, "Чорнобиль: 87 → 198 згадок"),
                                 (axes[1], "dubrovnik", ORANGE, "Дубровник: 785 → 644 згадки")]:
        series = [("модель", e.loc[(case, "baseline")], e.loc[(case, "post")], GREY, 0)]
        for ref, nm, off in [("rater_a", "з поправкою, розмітник А", 1), ("rater_b", "з поправкою, розмітник Б", 2)]:
            s = g[(g.reference == ref) & (g.case == case)].set_index("period")
            series.append((nm, s.loc["baseline"], s.loc["post"], col if ref == "rater_a" else (LIGHTBLUE if case == "chernobyl" else LIGHTOR), off))
        for nm, b, p, c, off in series:
            xs = np.array([0, 1]) + (off - 1) * 0.12
            if nm == "модель":
                vals = [b.tourism_share, p.tourism_share]
                lo = [b.tourism_share_low, p.tourism_share_low]
                hi = [b.tourism_share_high, p.tourism_share_high]
            else:
                vals = [b.estimate, p.estimate]
                lo = [b.ci_low, p.ci_low]
                hi = [b.ci_high, p.ci_high]
            ax.plot(xs, np.array(vals) * 100, color=c, lw=1.4, marker="o" if nm != "модель" else "s", ms=5, label=nm, ls="--" if nm == "модель" else "-")
            ax.vlines(xs, np.array(lo) * 100, np.array(hi) * 100, color=c, lw=1.4, alpha=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["тра–жов 2018", "тра–жов 2019"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(40, 100)
    axes[0].set_ylabel("частка згадок про поїздку, %")
    axes[0].text(1.12, 93, "модель", fontsize=7.5, color=MUTED)
    axes[0].text(0.18, 61, "−6 в. п. (−20…+8)\nз поправкою за А", fontsize=7.5, color=BLUE)
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h, l, loc="lower right", fontsize=7)
    save(fig, "fig07_h2_share")


def fig09():
    d = pd.read_csv(R / "results/h2_cohorts.csv")
    d = d[(d.outcome == "tourism_any") & (d.horizon_days == 60)]
    rows = [("Фанати «Чорнобиля»", "chernobyl_show", "control_may", BLUE),
            ("Фанати «Сопрано»\n(негативний контроль)", "sopranos", "control_may", GREY),
            ("Фанати «Гри престолів»", "got", "control_apr", ORANGE),
            ("Учасники r/chernobyl\n(спільнота про місце)", "chernobyl_place", "control_may", INK)]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.axvline(1, color=INK, lw=0.8)
    y0 = np.arange(len(rows))[::-1] * 1.0
    for yi, (lab, coh, ctl, c) in zip(y0, rows):
        a = d[(d.cohort == coh) & (d.control == ctl) & (d.version == "A_all_authors")].iloc[0]
        b = d[(d.cohort == coh) & (d.control == ctl) & (d.version == "B_new_authors")].iloc[0]
        ax.plot([a.rr_mh_low, a.rr_mh_high], [yi + 0.18] * 2, color=c, lw=1.2, alpha=0.45)
        ax.plot(a.rr_mh, yi + 0.18, "D", mfc="white", mec=c, mew=1.3, ms=4.5)
        ax.plot([b.rr_mh_low, b.rr_mh_high], [yi - 0.18] * 2, color=c, lw=2.2)
        ax.plot(b.rr_mh, yi - 0.18, "o", color=c, ms=6.5)
        ax.text(2.05, yi + 0.18, f"усі автори ×{fmt(a.rr_mh)}", fontsize=7.5, color=MUTED, va="center")
        ax.text(2.05, yi - 0.18, f"нові автори ×{fmt(b.rr_mh)} ({fmt(b.rr_mh_low)}–{fmt(b.rr_mh_high)})", fontsize=7.5, color=INK, va="center", fontweight="bold")
    ax.set_yticks(y0)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 2.0)
    ax.set_xticks([0.6, 0.8, 1, 1.25, 1.5, 2])
    ax.set_xticklabels(["0,6", "0,8", "1", "1,25", "1,5", "2"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Відношення ризиків Мантеля–Гензеля\n(лог. шкала, 95% ДІ)")
    save(fig, "fig08_h3_rr")


def fig10():
    h = M["h8"]["breakdown_show_vs_place"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, key, title, col in [(axes[0], "show_subreddits", "писали в спільнотах серіалу", BLUE),
                                (axes[1], "place_subreddit", "писали в r/chernobyl", INK)]:
        v = h[key]
        a = v["A"] / v["nA"] * 100
        b = v["B"] / v["nB"] * 100
        ax.barh([1, 0], [a, b], color=[col, GREY], height=0.55)
        ax.text(a + 0.2, 1, f"{fmt(a, 1)}%  ({v['A']} з {v['nA']})", va="center", fontsize=8, color=INK, fontweight="bold")
        ax.text(b + 0.2, 0, f"{fmt(b, 1)}%  ({v['B']} з {v['nB']})", va="center", fontsize=8, color=INK)
        p = v["fisher_p_one_sided"]
        ax.set_title(f"{title}\nточний тест Фішера p = {fmt(p, 4) if p < 0.01 else fmt(p, 2)}", loc="left", fontsize=8.5, color=INK, fontweight="bold")
        ax.set_xlim(0, 12)
        ax.set_xlabel("частка авторів, %")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([1, 0])
    axes[0].set_yticklabels(["пишуть про Чорнобиль\nу туризмі (129)", "пишуть про Львів, Одесу\nчи Краків (674)"], color=INK)
    save(fig, "fig09_h3_reverse")


def fig11():
    br = M["h4"]["dazv_growth_break"]["results"]["main_may_oct"]
    g19 = br["break_2019"]["monthly_growth"]
    g18 = br["placebo_2018"]["monthly_growth"]
    tm = pd.read_csv(R / "results/h4_trends_monthly.csv")
    tm = tm[tm["query"] == "chernobyl_tour"].set_index("year_month")["index"]
    tr = {m: tm[f"2019-{m:02d}"] / tm[f"2018-{m:02d}"] for m in range(1, 11)}
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ms = list(range(1, 11))
    ax.plot(ms, [tr[m] for m in ms], color=BLUE, lw=1.2, ls=(0, (3, 2)), marker="o", ms=3, alpha=0.7)
    ax.plot(ms, [g18[f"{m:02d}"] for m in ms], color=GREY, lw=1.8, marker="o", ms=3.5)
    ax.plot(ms, [g19[f"{m:02d}"] for m in ms], color=INK, lw=2.4, marker="o", ms=4.5)
    ax.axvline(5 + 5 / 31, color=BLUE, lw=0.9, ls=(0, (3, 2)))
    ax.text(5.25, 1.12, "прем'єра", fontsize=7.5, color=BLUE)
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 5, 10])
    ax.set_yticklabels(["×1", "×1,5", "×2", "×3", "×5", "×10"])
    ax.minorticks_off()
    ax.set_ylim(0.9, 13)
    ax.set_xticks(ms)
    ax.set_xticklabels(MON[:10])
    ax.set_xlim(0.7, 11.6)
    ax.text(7.15, tr[7] * 1.02, "пошук «chernobyl tour»\n2019 / 2018", fontsize=7.5, color=BLUE, va="bottom")
    ax.text(10.15, g19["10"] * 1.04, "відвідувачі\n2019 / 2018", fontsize=7.5, color=INK, va="bottom", fontweight="bold")
    ax.text(10.15, g18["10"] * 0.94, "відвідувачі\n2018 / 2017", fontsize=7.5, color=MUTED, va="top")
    ax.annotate("червень: пошук ×11,3,\nвідвідувачі ×1,86", xy=(6, tr[6]), xytext=(6.6, 9.2), fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.text(1.0, 2.55, "відвідувачі: ×1,75 до прем'єри і ×1,75 після", fontsize=8, color=INK, fontweight="bold")
    ax.set_ylabel("ріст до того самого місяця\nпопереднього року (лог. шкала)")
    save(fig, "fig10_h4_zone")


def fig12():
    rel = M["h4"]["dubrovnik_county_vs_croatia"]
    r19 = rel["arrivals_2019_vs_2018"]["monthly_relative_growth"]
    r18 = rel["arrivals_2018_vs_2017"]["monthly_relative_growth"]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ms = list(range(1, 13))
    ax.axhline(1, color=INK, lw=0.8)
    ax.axvspan(4 + 13 / 30, 5 + 19 / 31, color=ORANGE, alpha=0.13, lw=0)
    ax.text(4.5, 1.40, "8-й сезон", fontsize=7.5, color=ORANGE)
    ax.plot(ms, [r18[f"{m:02d}"] for m in ms], color=GREY, lw=1.6, marker="o", ms=3.5)
    ax.plot(ms, [r19[f"{m:02d}"] for m in ms], color=ORANGE, lw=2.3, marker="o", ms=4.5)
    ax.text(12.2, r19["12"], "2019 / 2018", color=ORANGE, fontsize=7.5, va="center", fontweight="bold")
    ax.text(12.2, r18["12"], "2018 / 2017", color=MUTED, fontsize=7.5, va="center")
    ax.text(1.0, 1.43, "січ–бер: ×1,33 (1,23–1,45)\nще до сезону", fontsize=7.5, color=INK)
    ax.text(6.0, 1.22, "тра–жов: ×1,05 (0,98–1,11), p = 0,13", fontsize=8, color=INK, fontweight="bold")
    ax.set_xticks(ms)
    ax.set_xticklabels(MON)
    ax.set_xlim(0.6, 13.6)
    ax.set_ylim(0.8, 1.5)
    ax.set_yticks([0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5])
    ax.set_yticklabels(["0,8", "0,9", "1", "1,1", "1,2", "1,3", "1,4", "1,5"])
    ax.set_ylabel("ріст приїздів у жупанію ÷\nріст приїздів у Хорватію")
    save(fig, "fig11_h4_dubrovnik")


for f in [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12]:
    f()
print(f"saved to {OUT}")
