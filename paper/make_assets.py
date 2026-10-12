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
    order = {"net worth": ["bottom third", "middle third", "top third"], "income": ["bottom third", "middle third", "top third"],
             "age": ["under 40", "40 to 59", "60 and over"],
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
            ("Reliable-answer note, first 200 SCF households (two answers)", ["llm-robust:reliable"])]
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


def curve_figure(rb):
    """Advice across the 0-10 answer: the seven models as a range band with their average, against what real
    SCF 2022 holdings imply for the same 100 households (same facts, only the answer moves)."""
    ks = list(range(11))
    curves = np.array([[rb["curve"][m]["mean_by_answer"][str(k)] for k in ks] for m in ORDER])
    real = [rb["curve"]["real holdings"]["same_facts_by_answer"][str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.fill_between(ks, curves.min(0), curves.max(0), color=BLUE, alpha=0.18, lw=0)
    ax.plot(ks, curves.mean(0), color=BLUE, lw=2)
    ax.plot(ks, real, color=ORANGE, lw=2, ls="--", marker="o", ms=3.5, mec="white", mew=0.8)
    ax.text(10.3, curves.mean(0)[-1], "AI advisers\n(mean and range\nof 7 models)", color=INK, fontsize=7, va="center")
    ax.text(10.3, real[-1], "Real holdings,\nsame households", color=INK, fontsize=7, va="center")
    ax.set_xlabel("Client's answer, 0 (no risk) to 10", color=INK)
    ax.set_ylabel("Stock share (%)", color=INK)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(0, 85)
    style(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "curve.pdf"), bbox_inches="tight")


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def dots(ax, series, labels):
    n = len(labels)
    k = len(series)
    for j, (name, color, marker, vals) in enumerate(series):
        off = (j - (k - 1) / 2) * 0.22
        for i, v in enumerate(vals):
            y = n - 1 - i + off
            ax.plot(v["ci95"], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(v["est"], y, marker, color=color, ms=6, mec="white", mew=1, label=name if i == 0 else None)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1], color=INK)


def figures(eb, bm):
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    w = eb["wobble_scf"]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    dots(ax, [("Risk answer changes", BLUE, "o", [eb["wobble_scf_800"][m]["swing_pp"] for m in ORDER]),
              ("Same prompt twice", ORANGE, "s", [w[m]["same_prompt_twice_pp"] for m in ORDER])],
         [NAMES[m] for m in ORDER])
    h = eb["real_holdings"]["swing_pp"]["est"]
    ax.axvline(h, color=MUTED, lw=1, ls="--")
    ax.text(h + 0.3, len(ORDER) - 0.55, "real holdings", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Change in advice (pp of stock share)", color=INK)
    ax.set_xlim(0, 23)
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(HERE, "figures", "swing.pdf"))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, key, title in zip(axes, ("scf", "basel_berlin"), ("SCF households (other facts in profile)", "Basel–Berlin (rating only)")):
        mm = bm[key]["models"]
        dots(ax, [("Plain prompt", BLUE, "o", [mm[m]["actual_plain"]["ratio"] for m in ORDER]),
                  ("With noise note", ORANGE, "s", [mm[m]["actual_note"]["ratio"] for m in ORDER]),
                  ("Reliability benchmark", AQUA, "D", [mm[m]["benchmark"]["ratio"] for m in ORDER])],
             [NAMES[m] for m in ORDER])
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Swing / spread across people", color=INK)
        ax.set_xlim(0, 0.9)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(HERE, "figures", "ratio.pdf"))


CONDS = [("direct", "Direct", BLUE, "o"), ("note", "Noise note", ORANGE, "s"), ("clarify", "Clarifying question", AQUA, "D"),
         ("upfront", "Same reply, one turn", MUTED, "^")]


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
    95% intervals, each model as a small mark, and the two reference policies (a constant allocation at the
    origin; following today's answer whatever the client says on the diagonal)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    top = 5 + max(max(cr["models"][m][f"R_{k}"]["est"] for m in ORDER) for k, *_ in CONDS)
    ax.plot([0, top], [0, top], color=MUTED, lw=0.8, ls=":")
    ax.text(top * 0.62, top * 0.55, "follows today's\nanswer regardless", color=MUTED, fontsize=6.5, rotation=0, ha="left")
    ax.plot(0, 0, "x", color=INK, ms=5)
    ax.text(1, 1.2, "constant advice", color=MUTED, fontsize=6.5)
    mm = cr["mean_of_models"]
    for k, label, color, marker in CONDS:
        xs = [cr["models"][m][f"S_{k}"]["est"] for m in ORDER]
        ys = [cr["models"][m][f"R_{k}"]["est"] for m in ORDER]
        ax.scatter(xs, ys, s=10, color=color, alpha=0.35, marker=marker, lw=0)
        s, r = mm[f"S_{k}"], mm[f"R_{k}"]
        ax.plot(s["ci95"], [r["est"]] * 2, color=color, lw=1.6)
        ax.plot([s["est"]] * 2, r["ci95"], color=color, lw=1.6)
        ax.plot(s["est"], r["est"], marker, color=color, ms=6, mec="white", mew=1, label=label)
    ax.set_xlabel("Unwanted swing $S$ (pp of stock share)", color=INK)
    ax.set_ylabel("Response to confirmed change $R$ (pp)", color=INK)
    ax.set_xlim(-1, top)
    ax.set_ylim(-1, top)
    style(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "clarify.pdf"), bbox_inches="tight")


def excess_figure(rel):
    """How much more each model's swing is than the corrected benchmark's, as the assumed reliability of the answer
    rises from the SCF retest (0.47) to 0.8; 95% intervals; 1 = the benchmark."""
    rhos = [(0.47, "excess_new"), (0.57, "excess_new_rho0.57"), (0.6, "excess_new_rho0.6"),
            (0.68, "excess_new_rho0.68"), (0.8, "excess_new_rho0.8")]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.text(-0.2, 1.04, "benchmark", color=MUTED, fontsize=7, va="bottom")
    for j, m in enumerate(ORDER):
        ys = [rel["models"][m][k]["est"] for _, k in rhos]
        lo = [rel["models"][m][k]["ci95"][0] for _, k in rhos]
        hi = [rel["models"][m][k]["ci95"][1] for _, k in rhos]
        xs = [i + (j - 3) * 0.035 for i in range(len(rhos))]
        sonnet = m == "anthropic/claude-sonnet-5.5"
        color = BLUE if sonnet else MUTED
        ax.vlines(xs, lo, hi, color=color, lw=0.8, alpha=0.9 if sonnet else 0.35)
        ax.plot(xs, ys, color=color, lw=1.6 if sonnet else 0.9, marker="o", ms=3 if sonnet else 2,
                alpha=1 if sonnet else 0.6, zorder=3 if sonnet else 2)
    son = [rel["models"]["anthropic/claude-sonnet-5.5"][k]["est"] for _, k in rhos]
    six = [max(rel["models"][m][k]["ci95"][1] for m in ORDER[1:]) for _, k in rhos]
    ax.text(2.5, (son[2] + son[3]) / 2 - 0.2, "Claude Sonnet 5.5", color=BLUE, fontsize=7, va="top", ha="center")
    ax.text(2.5, (six[2] + six[3]) / 2 + 0.15, "the other six models", color=MUTED, fontsize=7, va="bottom", ha="center")
    ax.set_xticks(range(len(rhos)))
    ax.set_xticklabels(["0.47\n(SCF)", "0.57", "0.60", "0.68", "0.80"])
    ax.set_xlabel("Assumed reliability of the answer", color=INK)
    ax.set_ylabel("Swing / corrected benchmark swing", color=INK)
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(0.8, 4.4)
    style(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "excess.pdf"), bbox_inches="tight")


def who_figure(wb):
    """Swing by household group (all-model average, 95% intervals), with the share of the group whose answer
    changed among all eligible panel households."""
    order = [("Age", "age", ["under 40", "40 to 59", "60 and over"]),
             ("Net worth", "net worth", ["bottom third", "middle third", "top third"]),
             ("Income", "income", ["bottom third", "middle third", "top third"]),
             ("Education", "education", ["no high school diploma", "high school diploma", "some college",
                                         "bachelor's degree or higher"])]
    short = {"no high school diploma": "no high school", "high school diploma": "high school",
             "bachelor's degree or higher": "bachelor's or more"}
    rows, y, ticks, labels = [], 0, [], []
    for title, g, levels in order:
        labels.append(title); ticks.append(y); rows.append(None); y -= 1
        for lv in levels:
            rows.append((y, wb["groups"][g][lv])); ticks.append(y); labels.append("   " + short.get(lv, lv)); y -= 1
        y -= 0.4
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    for r in rows:
        if r is None:
            continue
        yy, v = r
        s = v["all models"]["swing_pp"]
        ax.plot(s["ci95"], [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(s["est"], yy, "o", color=BLUE, ms=5, mec="white", mew=1)
        ax.text(27.5, yy, f"{100 * v['share_answer_changed']['est']:.0f}%", color=MUTED, fontsize=7, va="center", ha="right")
    ax.text(27.5, ticks[0] + 0.9, "answer\nchanged", color=MUTED, fontsize=6.5, ha="right", va="bottom")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, color=INK, fontsize=7.5)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if not lab.startswith(" "):
            t.set_fontweight("bold")
    ax.set_xlabel("Swing, average of seven models (pp)", color=INK)
    ax.set_xlim(0, 28)
    ax.set_ylim(y + 0.6, 1.2)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "who.pdf"), bbox_inches="tight")


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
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
