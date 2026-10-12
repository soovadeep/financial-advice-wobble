"""Build the paper's tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from the result files at
the repo root. No API calls; run after error_bars.py, benchmark.py and llm_robust.py analyze.

Run: python3 paper/make_assets.py
"""
import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAMES = {"anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5", "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
         "openai/gpt-6.1-sol": "GPT-6.1 Sol", "openai/gpt-6-luna": "GPT-6 Luna",
         "google/gemini-3.8-flash": "Gemini 3.8 Flash", "x-ai/grok-4.7": "Grok 4.7",
         "mistralai/mistral-large-4-0": "Mistral Large 4"}
ORDER = list(NAMES)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"


def load(name):
    with open(os.path.join(ROOT, name)) as f:
        return json.load(f)


def c(s, p=1):
    return f"{s['est']:.{p}f} {{\\scriptsize [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]}}"


def write(name, text):
    with open(os.path.join(HERE, "tables", name), "w") as f:
        f.write(text)


def tables(eb, bm, scf, rr, rel=None):
    rows = [f"SCF panel, 4 levels, 2 years & {scf['n']:,} & {scf['retest_r']['est']:.2f} & "
            f"{100 * scf['share_changed']['est']:.0f}\\% \\\\",
            f"Basel--Berlin, 0--10, 6 months (Berlin) & {rr['n']} & {rr['retest_r']['SOEPfin']:.2f} & "
            f"{100 * rr['fin_rating_change']['share_2plus']:.0f}\\% ($\\geq$2 pts) \\\\",
            f"\\quad Basel and Berlin pooled (audit sample) & {rr['pooled_basel_berlin']['n']} & "
            f"{rr['pooled_basel_berlin']['retest_r']:.2f} & {100 * rr['pooled_basel_berlin']['share_2plus']:.0f}\\% ($\\geq$2 pts) \\\\"]
    write("noise.tex", "\\begin{tabular}{lrll}\n\\toprule\nSample & $n$ & $r$ & Changed \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    w, w8 = eb["wobble_scf"], eb["wobble_scf_800"]
    rows = []
    for m in ORDER:
        u = w8[m]
        rows.append(f"{NAMES[m]} & {c(u['swing_pp'])} & {c(u['swing_if_answer_changed_pp'])} & "
                    f"{c(w[m]['same_prompt_twice_pp'])} & {c(u['pp_per_level'])} \\\\")
    h = eb["real_holdings"]
    rows.append("\\midrule\nReal holdings & " + c(h["swing_pp"]) + " & & & " + c(h["pp_per_level"]) + " \\\\")
    write("wobble.tex", "\\begin{tabular}{lllll}\n\\toprule\n & Swing & Swing if answer changed & Same prompt twice & pp per level \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    rows = []
    for m in ORDER:
        s, b = bm["scf"]["models"][m], bm["basel_berlin"]["models"][m]
        rows.append(f"{NAMES[m]} & {c(s['actual_plain']['ratio'], 2)} & {c(s['actual_note']['ratio'], 2)} & "
                    f"{c(s['benchmark']['ratio'], 2)} & {c(rel['models'][m]['ratio_benchmark_new'], 2)} & "
                    f"{c(b['actual_plain']['ratio'], 2)} & "
                    f"{c(b['actual_note']['ratio'], 2)} & {c(b['benchmark']['ratio'], 2)} \\\\")
    write("ratio.tex", "\\begin{tabular}{llllllll}\n\\toprule\n & \\multicolumn{4}{c}{SCF households (first 200)} & \\multicolumn{3}{c}{Basel--Berlin} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n & & & \\multicolumn{2}{c}{Benchmark} & & & \\\\\n"
          "\\cmidrule(lr){4-5}\n & Plain & Note & Original & Corrected & Plain & Note & Benchmark \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def by_rho_table(rel):
    """Observed swing over the original and the corrected benchmark, and their paired difference, at the estimated
    reliability, at assumed reliabilities and on the latent scale (first 200 SCF households)."""
    cols = ["excess_{}", "excess_{}_rho0.57", "excess_{}_rho0.6", "excess_{}_rho0.68", "excess_{}_rho0.8",
            "latent_excess_{}"]
    panels = [("Corrected benchmark (rule fitted when told the answer is very reliable)", "new"),
              ("Original benchmark (rule fitted to plain-prompt answers)", "old"),
              ("Corrected minus original, paired", "new_minus_old")]
    body = []
    for title, key in panels:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for m in ORDER:
            o = rel["models"][m]
            cells = [c(o[f.format(key)], 2).replace("-", "$-$") for f in cols]
            body.append(f"\\quad {NAMES[m]} & " + " & ".join(cells) + " \\\\")
        body.append("\\addlinespace")
    body.pop()
    write("byrho.tex", "\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{5}{c}{Reliability $\\rho$} & Latent \\\\\n"
          "\\cmidrule(lr){2-6}\n & 0.47 (estimated) & 0.57 & 0.6 & 0.68 & 0.8 & scale \\\\\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")


def robust_table(rb, eb):
    """The 800-household column repeats Table 2's swing (error_bars.py), so both tables show the same interval."""
    rows = []
    for m in ORDER:
        wd, mo = rb["wording"][m], eb["wobble_scf_800"][m]
        rows.append(f"{NAMES[m]} & " + " & ".join(c(wd[k]["swing_pp"]) for k in ("plain", "fiduciary", "client", "mix"))
                    + f" & {c(mo['swing_pp'])} \\\\")
    write("robust.tex", "\\begin{tabular}{llllll}\n\\toprule\n & \\multicolumn{4}{c}{Prompt wording (100 households)} & 800 households \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\n & Original & Fiduciary & Client voice & Three assets & Original \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def fixes_table(eb):
    rows = []
    for m in ORDER:
        f = eb["fixes"][m]
        sc, bb = f["scf"]["unweighted"], f["bb"]
        rows.append(f"{NAMES[m]} & {sc['plain']['swing_pp']['est']:.1f} & {sc['note']['swing_pp']['est']:.1f} & "
                    f"{c(sc['note']['minus_plain']['ratio'], 2)} & {c(sc['note']['minus_plain']['mean_share'])} & "
                    f"{bb['rating']['swing_pp']['est']:.1f} & {bb['note']['swing_pp']['est']:.1f} & {bb['money']['swing_pp']['est']:.1f} & "
                    f"{c(bb['money']['minus_rating']['mean_share'])} \\\\")
    write("fixes.tex", "\\begin{tabular}{lrrllrrrl}\n\\toprule\n & \\multicolumn{4}{c}{SCF households (first 200)} & \\multicolumn{4}{c}{Basel--Berlin (171 people)} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & \\multicolumn{2}{c}{Swing} & Note: $\\Delta$ ratio & Note: $\\Delta$ mean & \\multicolumn{3}{c}{Swing} & Money: $\\Delta$ mean \\\\\n"
          " & Plain & Note & & & Rating & Note & Money & \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def who_table(wb, rc):
    order = {"age": ["under 40", "40 to 59", "60 and over"],
             "net worth": ["bottom third", "middle third", "top third"], "income": ["bottom third", "middle third", "top third"],
             "education": ["no high school diploma", "high school diploma", "some college", "bachelor's degree or higher"]}
    rows = []
    for g, levels in order.items():
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{g.capitalize()} (2007)}}}} \\\\")
        for lv in levels:
            r = wb["groups"][g][lv]
            a = r["all models"]
            lo = min(r[m]["swing_pp"]["est"] for m in ORDER)
            hi = max(r[m]["swing_pp"]["est"] for m in ORDER)
            aud = rc["changes_on_audited_800"][g][lv]
            rows.append(f"\\quad {lv.replace(chr(39), chr(39))} & {r['n_profiles']} & {100 * r['share_answer_changed']['est']:.0f}\\% & {100 * aud:.0f}\\% & "
                        f"{c(a['swing_pp'])} & {a['swing_if_changed_pp']:.1f} & {lo:.1f}--{hi:.1f} \\\\")
    write("who.tex", "\\begin{tabular}{lrrrlrr}\n\\toprule\n & & \\multicolumn{2}{c}{Answer changed} & & & \\\\\n\\cmidrule(lr){3-4}\n & Profiles & All eligible & Audited & Swing, all models & Swing if changed & Range across models \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def accounting_table(rc):
    """Every request behind the paper, grouped by run, from review_checks.py's accounting."""
    a = rc["accounting"]
    runs = [("Main audit, first 200 households (two answers, two repeats)", ["llm-wobble:main"]),
            ("Main audit, other 600 households (two answers)", ["llm-robust:more"]),
            ("Noise note, first 200 SCF households (two answers)", ["llm-fix:scf_note"]),
            ("Basel--Berlin, 171 people (two ratings; rating, note, money questions)",
             ["llm-robust:bbfix_rating", "llm-robust:bbfix_note", "llm-robust:bbfix_money"]),
            ("Basel--Berlin, first run (rating shown one point high; not used)",
             ["llm-fix:bb_rating", "llm-fix:bb_note", "llm-fix:bb_money"]),
            ("Rewordings, first 100 households (three prompts)",
             ["llm-robust:wording_fiduciary", "llm-robust:wording_client", "llm-robust:wording_mix"]),
            ("Response curve, 100 SCF 2022 households (answers 0--10)", ["llm-robust:curve"]),
            ("Temperature 0, first 100 households", ["llm-robust:temp0"]),
            ("Reliable-answer note, first 200 SCF households (two answers)", ["llm-robust:reliable"]),
            ("Clarification test, pilot, 25 other SCF households", ["llm-robust:clarifypilot"]),
            ("Clarification test, first 200 SCF households (four conditions, two repeats)", ["llm-robust:clarify"])]
    keys = [k for _, ks in runs for k in ks]
    assert sorted(keys) == sorted(k for k in a if k != "total"), "accounting groups do not cover every run"
    rows = []
    for label, ks in runs + [("Total", ["total"])]:
        v = {f: sum(a[k][f] for k in ks) for f in ("requests", "readable", "extra_attempts", "cost_usd")}
        n = {f: f"{v[f]:,}".replace(",", "{,}") for f in ("requests", "readable", "extra_attempts")}
        rows.append(("\\midrule\n" if label == "Total" else "") +
                    f"{label} & {n['requests']} & {n['readable']} & {n['extra_attempts']} & {v['cost_usd']:.2f} \\\\")
    write("accounting.tex", "\\begin{tabular}{lrrrr}\n\\toprule\nRun & Requests & Readable & Retried & Fees (\\$) \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------------------------------------------------
# Figures. Text is set by LaTeX in Linux Libertine, the paper's own font, when LaTeX is available (needs the
# libertine, newtx and cm-super packages); otherwise matplotlib's serif. Every figure is exactly W wide and is
# included at its natural size, so text prints at the size set here in every figure.
W = 4.7
LIGHT, AXIS = "#9a9893", "#bdbcb6"


def setup_style():
    base = {"font.family": "serif", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
            "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": AXIS,
            "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 2.5,
            "ytick.major.size": 0, "xtick.major.width": 0.6, "lines.solid_capstyle": "round",
            "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
            "pdf.fonttype": 42, "figure.constrained_layout.use": True,
            "figure.constrained_layout.w_pad": 0.01, "figure.constrained_layout.h_pad": 0.01}
    plt.rcParams.update(base)
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble":
                         r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}"})
    try:
        fig = plt.figure()
        fig.text(0.5, 0.5, r"test $\rho$")
        fig.canvas.draw()
        plt.close(fig)
    except Exception:
        plt.close("all")
        plt.rcParams.update({"text.usetex": False})
        print("LaTeX text unavailable; figures use matplotlib's serif font")


def tex(s):
    """Escape % for LaTeX text (a no-op difference when LaTeX is off)."""
    return s.replace("%", r"\%") if plt.rcParams["text.usetex"] else s


def frame(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid == "x":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(HERE, "figures", name))
    plt.close(fig)


def dots(ax, series, labels):
    n, k = len(labels), len(series)
    for j, (name, color, marker, vals) in enumerate(series):
        off = (j - (k - 1) / 2) * 0.24
        for i, v in enumerate(vals):
            y = n - 1 - i + off
            ax.plot(v["ci95"], [y, y], color=color, lw=1.4, solid_capstyle="round")
            ax.plot(v["est"], y, marker, color=color, ms=4.5, mec="white", mew=0.8,
                    label=name if i == 0 else None, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1], color=INK)


def figures(eb, bm):
    """Figure 1: swing when only the answer changes, against the same prompt asked twice."""
    w = eb["wobble_scf"]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    h = eb["real_holdings"]["swing_pp"]["est"]
    ax.axvline(h, color=LIGHT, lw=0.8)
    ax.text(h + 0.3, -0.75, "real holdings", color=MUTED, fontsize=7, va="center")
    dots(ax, [("Risk answer changes", BLUE, "o", [eb["wobble_scf_800"][m]["swing_pp"] for m in ORDER]),
              ("Same prompt asked twice", ORANGE, "s", [w[m]["same_prompt_twice_pp"] for m in ORDER])],
         [NAMES[m] for m in ORDER])
    ax.set_xlabel("Change in recommended stock share (percentage points)")
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(-1.1, len(ORDER) - 0.5)
    frame(ax, "x")
    fig.legend(loc="outside upper center", ncol=2, handletextpad=0.4, columnspacing=1.5)
    save(fig, "swing.pdf")


def curve_figure(rb):
    """Figure 2: advice at every answer on the 0-10 scale with the household's facts fixed (100 SCF 2022
    households): the mean of the seven models with the range across them, and what real holdings imply for the
    same households."""
    ks = list(range(11))
    curves = np.array([[rb["curve"][m]["mean_by_answer"][str(k)] for k in ks] for m in ORDER])
    real = [rb["curve"]["real holdings"]["same_facts_by_answer"][str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(W, 2.4))
    ax.fill_between(ks, curves.min(0), curves.max(0), color=BLUE, alpha=0.16, lw=0)
    ax.plot(ks, curves.mean(0), color=BLUE, lw=2)
    ax.plot(ks, real, color=ORANGE, lw=2, marker="o", ms=3.5, mec="white", mew=0.7)
    ax.text(10.35, curves.mean(0)[-1], "AI advisers\n(mean and range\nof seven models)", color=INK, fontsize=8,
            va="center", linespacing=1.1)
    ax.text(10.35, real[-1], "Real holdings,\nsame households", color=INK, fontsize=8, va="center", linespacing=1.1)
    ax.set_xlabel("Client's answer to the risk question (0 = no risk, 10 = high risk)")
    ax.set_ylabel(tex("Stock share (%)"))
    ax.set_xticks(range(0, 11))
    ax.set_yticks(range(0, 81, 20))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0, 85)
    frame(ax, "y")
    save(fig, "curve.pdf")


def excess_figure(rel):
    """Figure 3: observed swing over the corrected benchmark swing for each model, one row per model: the track
    joins the estimates at the estimated reliability of the answer (0.47) and at 0.57, 0.68 and 0.8; lines are
    95% intervals at the two ends (all intervals in Table 7); 1 = the benchmark."""
    levels = [("excess_new", "0.47 (SCF estimate)", "#0d366b", "o", 4.6),
              ("excess_new_rho0.57", "0.57", "#1c5cab", "s", 4.0),
              ("excess_new_rho0.68", "0.68", "#3987e5", "^", 4.6),
              ("excess_new_rho0.8", "0.80", "#86b6ef", "D", 3.9)]  # one-hue ordinal ramp + shape
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.axvline(1, color=INK, lw=0.8, zorder=1)
    ax.text(1.03, len(ORDER) - 0.5, "benchmark", color=INK, fontsize=7.5, va="center")
    n = len(ORDER)
    for i, m in enumerate(ORDER):
        y = n - 1 - i
        v = [rel["models"][m][key] for key, *_ in levels]
        ax.plot([v[-1]["est"], v[0]["est"]], [y, y], color="#dcdbd6", lw=3.2, solid_capstyle="round", zorder=1)
        for e, (_, _, color, *_) in ((v[0], levels[0]), (v[-1], levels[-1])):
            ax.plot(e["ci95"], [y, y], color=color, lw=1.1, zorder=2)
        for e, (_, label, color, marker, ms) in zip(v, levels):
            ax.plot(e["est"], y, marker, color=color, ms=ms, mec="white", mew=0.7, zorder=3,
                    label=label if i == 0 else None)
    ax.set_yticks(range(n))
    ax.set_yticklabels([NAMES[m] for m in ORDER][::-1], color=INK)
    ax.set_xlabel("Observed swing over corrected benchmark swing")
    ax.set_xlim(0.85, 4.3)
    ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4])
    ax.set_xticklabels(["1", "1.5", "2", "2.5", "3", "3.5", "4"])
    ax.set_ylim(-0.6, n - 0.25)
    frame(ax, "x")
    fig.legend(loc="outside upper center", ncol=4, title="Assumed reliability of the risk answer",
               title_fontsize=8, handletextpad=0.2, columnspacing=1.2)
    save(fig, "excess.pdf")


def who_figure(wb):
    """Figure 4: swing by household group (all-model average, 95% intervals), with the share of the group whose
    answer changed among all eligible panel households."""
    order = [("Age", "age", ["under 40", "40 to 59", "60 and over"]),
             ("Net worth", "net worth", ["bottom third", "middle third", "top third"]),
             ("Income", "income", ["bottom third", "middle third", "top third"]),
             ("Education", "education", ["no high school diploma", "high school diploma", "some college",
                                         "bachelor's degree or higher"])]
    short = {"no high school diploma": "no high school diploma", "high school diploma": "high school diploma",
             "bachelor's degree or higher": "bachelor's degree or more"}
    rows, y, ticks, labels, heads = [], 0.0, [], [], []
    for title, g, levels in order:
        heads.append((y, title))
        y -= 1
        for lv in levels:
            rows.append((y, wb["groups"][g][lv]))
            ticks.append(y)
            labels.append(short.get(lv, lv))
            y -= 1
        y -= 0.35
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for yy, v in rows:
        s = v["all models"]["swing_pp"]
        ax.plot(s["ci95"], [yy, yy], color=BLUE, lw=1.4)
        ax.plot(s["est"], yy, "o", color=BLUE, ms=4.5, mec="white", mew=0.8, zorder=3)
        ax.text(1.1, yy, tex(f"{100 * v['share_answer_changed']['est']:.0f}%"), color=MUTED, fontsize=7,
                va="center", ha="right", transform=ax.get_yaxis_transform())
    bold = (lambda t: r"\textbf{" + t + "}") if plt.rcParams["text.usetex"] else (lambda t: t)
    for yy, title in heads:
        ax.text(-0.02, yy, bold(title), transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK,
                fontsize=7.5, fontweight="bold")
    ax.text(1.1, heads[0][0], "answer changed", color=MUTED, fontsize=6.5, ha="right", va="center",
            transform=ax.get_yaxis_transform())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, color=INK)
    ax.set_xlabel("Swing in points, mean of the seven models")
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlim(0, 25)
    ax.set_ylim(y + 0.6, 0.6)
    frame(ax, "x")
    save(fig, "who.pdf")


CONDS = [("direct", "Direct", BLUE, "o"), ("note", "Noise note", ORANGE, "s"), ("clarify", "Clarifying question", AQUA, "D"),
         ("upfront", "Same reply, one turn", "#7d7b76", "^")]


def clarify_table(cr):
    """Clarification experiment (clarify_check.py): swing S and response R by condition, and clarify's paired
    retention (95% interval) and level shift on the stable client (90% interval, the plan's no-shift test)."""
    def c90(s, p=1):
        return f"{s['est']:.{p}f} {{\\scriptsize [{s['ci90'][0]:.{p}f}, {s['ci90'][1]:.{p}f}]}}"
    rows = []
    for label, o in [(NAMES[m], cr["models"][m]) for m in ORDER] + [("Mean of models", cr["mean_of_models"])]:
        rows.append(("\\midrule\n" if label == "Mean of models" else "") + f"{label} & "
                    + " & ".join(f"{o[f'S_{k}']['est']:.1f}" for k, *_ in CONDS) + " & "
                    + " & ".join(f"{o[f'R_{k}']['est']:.1f}" for k, *_ in CONDS)
                    + f" & {c(o['retention_note'], 2)} & {c(o['retention_clarify'], 2)} & {c90(o['shiftA_clarify'])} \\\\")
    write("clarify.tex", "\\begin{tabular}{lrrrrrrrrlll}\n\\toprule\n"
          " & \\multicolumn{4}{c}{Unwanted swing $S$} & \\multicolumn{4}{c}{Response to confirmed change $R$} & "
          "\\multicolumn{2}{c}{Retention of $R$} & Clarify: shift, \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-11}\n"
          " & Direct & Note & Clarify & One turn & Direct & Note & Clarify & One turn & Note & Clarify & stable client \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def clarify_figure(cr):
    """Unwanted swing against response to a confirmed change, per condition: the mean of the seven models with
    95% intervals, each model as a small mark, and the two reference policies (constant advice at the origin;
    following today's answer whatever the client says, on the diagonal)."""
    fig, ax = plt.subplots(figsize=(W, 2.75))
    top = 5 * np.ceil((3 + max(cr["models"][m][f"R_{k}"]["est"] for m in ORDER for k, *_ in CONDS)) / 5)
    ax.plot([0, top], [0, top], color=LIGHT, lw=0.8, label="Follows today's answer\nwhatever the reply")
    ax.plot(0, 0, "x", color=INK, ms=4, mew=0.9, clip_on=False, zorder=4, ls="none", label="Constant advice")
    mm = cr["mean_of_models"]
    for k, label, color, marker in CONDS:
        xs = [cr["models"][m][f"S_{k}"]["est"] for m in ORDER]
        ys = [cr["models"][m][f"R_{k}"]["est"] for m in ORDER]
        ax.scatter(xs, ys, s=10, color=color, alpha=0.4, marker=marker, lw=0)
        s, r = mm[f"S_{k}"], mm[f"R_{k}"]
        z = 1 if k == "upfront" else 2
        ax.plot(s["ci95"], [r["est"]] * 2, color=color, lw=1.3, zorder=z)
        ax.plot([s["est"]] * 2, r["ci95"], color=color, lw=1.3, zorder=z)
        hollow = k == "upfront"
        ax.plot(s["est"], r["est"], marker, color=color, ms=5.5, mec=color if hollow else "white", mew=0.8,
                mfc="white" if hollow else color, label=label, zorder=4 if hollow else 3)
    ax.set_xlabel("Unwanted swing $S$ (points)")
    ax.set_ylabel("Response to a confirmed change $R$")
    ax.set_xlim(-1, top)
    ax.set_ylim(-1, top)
    ticks = np.arange(0, top + 1, 10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    frame(ax, "y")
    ax.tick_params(axis="y", length=2.5, width=0.6)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[2:] + h[:2], l[2:] + l[:2], loc="center left", bbox_to_anchor=(1.04, 0.5), borderaxespad=0,
              handletextpad=0.5, labelspacing=0.8, title="Mean of the seven models\n(small marks: each model)",
              title_fontsize=8, alignment="left")
    save(fig, "clarify.pdf")


def main():
    setup_style()
    eb, bm = load("error-bars-results.json"), load("benchmark-results.json")
    scf, rr = load("scf-panel-retest-results.json"), load("rating-retest-results.json")
    rel = load("reliable-check-results.json")
    tables(eb, bm, scf, rr, rel)
    by_rho_table(rel)
    excess_figure(rel)
    figures(eb, bm)
    if os.path.exists(os.path.join(ROOT, "llm-robust-results.json")):
        rb = load("llm-robust-results.json")
        robust_table(rb, eb)
        curve_figure(rb)
    fixes_table(eb)
    if os.path.exists(os.path.join(ROOT, "who-bears-results.json")):
        who_table(load("who-bears-results.json"), load("review-checks-results.json"))
        who_figure(load("who-bears-results.json"))
    accounting_table(load("review-checks-results.json"))
    cfile = os.environ.get("CLARIFY_RESULTS", "clarify-results.json")
    if os.path.exists(os.path.join(ROOT, cfile)):
        cr = load(cfile)
        clarify_table(cr)
        clarify_figure(cr)
    print("tables and figures written under", HERE)


if __name__ == "__main__":
    main()
