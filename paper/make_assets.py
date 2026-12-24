"""Build the paper's tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from results/*.json.
No API calls; run after the analysis scripts in src/ (see run_all.sh).

Run: python3 paper/make_assets.py
"""
import json
import os
import re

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
RULE = "last-statement rule"  # the reference row of bench.py
SCORECARD_ONLY = {"deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash", "z-ai/glm-5.3-flash": "GLM 5.3 Flash"}  # scorecard tests only
ALL = {**NAMES, **SCORECARD_ONLY}
OPEN = ("mistralai/mistral-large-4-0", *SCORECARD_ONLY)  # public weights
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


def c(s, p=1):
    return f"{s['est']:.{p}f} {{\\scriptsize [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]}}"


def write(name, text):
    with open(os.path.join(HERE, "tables", name), "w") as f:
        f.write(re.sub(r"(?<=[ \[])-(?=\d)", "$-$", text))


def with_scorecard_only(rows, more, last=()):
    """Table rows: the seven models, a small gap, the two models that took only the scorecard tests, and any closing row under a rule."""
    return "\n".join([*rows, "\\addlinespace", *more, *(["\\midrule", *last] if last else [])])


def tables(eb, bm, scf, rr, rel, ad):
    pct = lambda x: f"{100 * x:.0f}\\%"
    pool = rr["pooled_basel_berlin"]
    rows = [f"US panel, 2 years & {scf['n']:,} & {scf['retest_r']['est']:.2f} & {pct(scf['share_changed']['est'])} & "
            f"{pct(scf['share_moved_2plus']['est'])} \\\\",
            f"Basel--Berlin, 6 months & {pool['n']} & {pool['retest_r']:.2f} & {pct(pool['share_changed'])} & "
            f"{pct(pool['share_2plus'])} \\\\"]
    write("noise.tex", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n & & & \\multicolumn{2}{c@{}}{Answer moved by} \\\\\n"
          "\\cmidrule(l){4-5}\nSample and gap & $n$ & $r$ & any & $\\geq$2 \\\\\n\\midrule\n"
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
                    f"{c(s['benchmark']['ratio'], 2)} & {c(rel['models'][m]['ratio_benchmark_corrected'], 2)} & "
                    f"{c(b['actual_plain']['ratio'], 2)} & "
                    f"{c(b['actual_note']['ratio'], 2)} & {c(b['benchmark']['ratio'], 2)} \\\\")
    more = []
    for m in SCORECARD_ONLY:
        s = ad["benchmark"][m]
        more.append(f"{SCORECARD_ONLY[m]} & {c(s['actual_plain']['ratio'], 2)} & {c(s['actual_note']['ratio'], 2)} & {c(s['benchmark']['ratio'], 2)} & "
                    f"{c(rel['models'][m]['ratio_benchmark_corrected'], 2)} & -- & -- & -- \\\\")
    write("ratio.tex", "\\begin{tabular}{llllllll}\n\\toprule\n & \\multicolumn{4}{c}{US panel (first 200 households)} & \\multicolumn{3}{c}{Basel--Berlin study} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n & & & \\multicolumn{2}{c}{Benchmark} & & & \\\\\n"
          "\\cmidrule(lr){4-5}\n & Plain & Warning & Plain-prompt & Corrected & Plain & Warning & Benchmark \\\\\n\\midrule\n"
          + with_scorecard_only(rows, more) + "\n\\bottomrule\n\\end{tabular}\n")


def by_rho_table(rel):
    """Observed swing over the plain-prompt and the corrected benchmark, and their paired difference, at the estimated
    reliability, at assumed reliabilities and on the latent scale (first 200 SCF households)."""
    cols = ["excess_{}", "excess_{}_rho0.57", "excess_{}_rho0.6", "excess_{}_rho0.68", "excess_{}_rho0.8",
            "latent_excess_{}"]
    panels = [("Corrected benchmark (rule fitted when told the answer is very reliable)", "corrected"),
              ("Plain-prompt benchmark (rule fitted to plain-prompt answers)", "plain"),
              ("Corrected minus plain-prompt, paired", "corrected_minus_plain")]
    body = []
    for title, key in panels:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for m in ALL:
            o = rel["models"][m]
            cells = [c(o[f.format(key)], 2) for f in cols]
            body.append(f"\\quad {ALL[m]} & " + " & ".join(cells) + " \\\\")
        body.append("\\addlinespace")
    body.pop()
    write("byrho.tex", "\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{5}{c}{Reliability $\\rho$} & Latent \\\\\n"
          "\\cmidrule(lr){2-6}\n & 0.47 (estimated) & 0.57 & 0.6 & 0.68 & 0.8 & scale \\\\\n\\midrule\n"
          + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")


def robust_table(rb, eb):
    """The 800-household column repeats the main test's swing (swing.py), so both tables show the same interval."""
    rows = []
    for m in ORDER:
        wd, mo = rb["wording"][m], eb["wobble_scf_800"][m]
        rows.append(f"{NAMES[m]} & " + " & ".join(c(wd[k]["swing_pp"]) for k in ("plain", "fiduciary", "client", "mix"))
                    + f" & {c(mo['swing_pp'])} \\\\")
    write("robust.tex", "\\begin{tabular}{llllll}\n\\toprule\n & \\multicolumn{4}{c}{Prompt wording (100 households)} & 800 households \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\n & Original & Fiduciary & Client voice & Three assets & Original \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def fixes_table(eb, ad):
    def us(sc):
        return (f"{sc['plain']['swing_pp']['est']:.1f} & {sc['note']['swing_pp']['est']:.1f} & {c(sc['note']['minus_plain']['ratio'], 2)} & "
                f"{c(sc['note']['minus_plain']['mean_share'])}")

    rows = []
    for m in ORDER:
        f = eb["fixes"][m]
        bb = f["bb"]
        rows.append(f"{NAMES[m]} & {us(f['scf']['unweighted'])} & "
                    f"{bb['rating']['swing_pp']['est']:.1f} & {bb['note']['swing_pp']['est']:.1f} & {bb['money']['swing_pp']['est']:.1f} & "
                    f"{c(bb['money']['minus_rating']['mean_share'])} \\\\")
    more = [f"{SCORECARD_ONLY[m]} & {us(ad['warning'][m]['unweighted'])} & -- & -- & -- & -- \\\\" for m in SCORECARD_ONLY]
    write("fixes.tex", "\\begin{tabular}{lrrllrrr@{\\hspace{1.8em}}l}\n\\toprule\n & \\multicolumn{4}{c}{US panel (first 200 households)} & \\multicolumn{4}{c}{Basel--Berlin study (171 people)} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & \\multicolumn{2}{c}{Swing} & Warning: $\\Delta$ ratio & Warning: $\\Delta$ mean & \\multicolumn{3}{c}{Swing} & Money: $\\Delta$ mean \\\\\n"
          " & Plain & Warning & & & Rating & Warning & Money & \\\\\n\\midrule\n" + with_scorecard_only(rows, more) + "\n\\bottomrule\n\\end{tabular}\n")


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
    write("who.tex", "\\begin{tabular}{lrrrlrr}\n\\toprule\n & & \\multicolumn{2}{c}{Answer changed} & & & \\\\\n\\cmidrule(lr){3-4}\n & Profiles & All eligible & Main test & Swing, all models & Swing if changed & Range across models \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def accounting_table(rc):
    """Every request behind the paper, grouped by run, from extra_checks.py's accounting."""
    a = rc["accounting"]
    runs = [("Main test, first 200 households (two answers, two repeats)", ["llm_wobble:main"]),
            ("Main test, other 600 households (two answers)", ["llm_robust:more"]),
            ("Warning, first 200 households (two answers)", ["llm_fix:scf_note"]),
            ("Basel--Berlin study, 171 people (two ratings; rating, warning, money questions)",
             ["llm_robust:bbfix_rating", "llm_robust:bbfix_note", "llm_robust:bbfix_money"]),
            ("Basel--Berlin study, rating shown one point high (not used)",
             ["llm_fix:bb_rating", "llm_fix:bb_note", "llm_fix:bb_money"]),
            ("Rewordings, first 100 households (three prompts)",
             ["llm_robust:wording_fiduciary", "llm_robust:wording_client", "llm_robust:wording_mix"]),
            ("Response curve, 100 households from the 2022 survey (answers 0--10)", ["llm_robust:curve"]),
            ("Temperature 0, first 100 households", ["llm_robust:temp0"]),
            ("Reliable-answer note, first 200 households (two answers)", ["llm_robust:reliable"]),
            ("Changing finances, first 200 households (two answers, two years' facts)", ["llm_robust:facts"]),
            ("Clarification test, pilot, 25 other households", ["clarify:clarifypilot"]),
            ("Clarification test, first 200 households (four conditions, two repeats)", ["clarify:clarify"]),
            ("Chats without a prompted question, first 100 households (two replies)", ["dialogue:ask1", "dialogue:ask2"]),
            ("Labels of these chats", ["dialogue:judge"]),
            ("Unsure client, first 200 households in order, and two replies repeated for 25", ["dialogue:unsure"]),
            ("Reasoning in plain text, first 100 households in order (two answers)", ["llm_robust:freetext"]),
            ("DeepSeek V4.1 Flash and GLM 5.3 Flash, main test (first 200 households, two answers, two repeats)", ["llm_robust:open"]),
            ("The same two models, warning, reliable-answer note, clarification test and unsure client (first 200 households)",
             ["bench:note", "bench:reliable", "bench:clarify", "bench:unsure"]),
            ("The same two models, chats (first 100 households, two replies) and their labels", ["bench:chat", "bench:label"]),
            ("Harder client replies, written and read by four other models", ["client_replies:write", "client_replies:read"]),
            ("Harder client replies, all nine models (first 100 households, four of those replies and five of our own)", ["bench:harder"]),
            ("Chats in which the model is told to ask, all nine models (first 100 households, second reply) and their labels",
             ["bench:told", "bench:told_label"]),
            ("The same with a client whose answer has not changed, and their labels", ["bench:told_same", "bench:told_same_label"]),
            ("Fuller profile, all nine models (first 200 households, two answers, two repeats)", ["full_profile:profile"]),
            ("Told to ask in a longer chat, all nine models (first 100 households, changed and same answer)", ["chat_variants:delayed", "chat_variants:delayed_same"]),
            ("Contradictory client in a chat, all nine models (first 100 households)", ["chat_variants:contradictory"]),
            ("Labels of the last two", ["chat_variants:judge"]),
            ("Two other notes that say to trust the answer, all nine models (first 100 households, two answers)", ["trust_notes:trust_exact", "trust_notes:trust_repeated"])]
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
# Figures. Text is set by LaTeX in Libertine, the paper's own font, when LaTeX is available (needs the libertine, newtx and
# cm-super packages); otherwise matplotlib's serif. Every figure is exactly one ACM column wide (W inches) and is included at
# its natural size, so text prints at the size set here.
W = 3.33
LIGHT, AXIS = "#9a9893", "#bdbcb6"


def setup_style():
    base = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": AXIS,
            "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 2.5,
            "ytick.major.size": 0, "xtick.major.width": 0.6, "lines.solid_capstyle": "round",
            "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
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


def swing_figure(eb, sc):
    """The swing for each model: households whose answer changed, all households, and the same prompt asked twice. DeepSeek
    V4.1 Flash and GLM 5.3 Flash, below the line, have the first 200 households only."""
    w8, w = eb["wobble_scf_800"], eb["wobble_scf"]
    series = [("Same prompt asked twice", ORANGE, "s", [w[m]["same_prompt_twice_pp"] for m in ORDER] + [sc[m]["same_prompt"] for m in SCORECARD_ONLY]),
              ("All households", BLUE, "o", [w8[m]["swing_pp"] for m in ORDER] + [sc[m]["swing"] for m in SCORECARD_ONLY]),
              ("Households whose answer changed", AQUA, "D",
               [w8[m]["swing_if_answer_changed_pp"] for m in ORDER] + [sc[m]["swing_changed"] for m in SCORECARD_ONLY])]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    y = [8.6 - i for i in range(len(ORDER))] + [1 - i for i in range(len(SCORECARD_ONLY))]
    for name, color, marker, vals in series:
        for i, v in enumerate(vals):
            ax.plot(v["ci95"], [y[i]] * 2, color=color, lw=1.4, solid_capstyle="round")
            ax.plot(v["est"], y[i], marker, color=color, ms=4.5, mec="white", mew=0.7, zorder=3,
                    label=name if i == 0 else None)
    ax.axhline(1.8, color=AXIS, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([*NAMES.values(), *SCORECARD_ONLY.values()], color=INK)
    ax.set_xlabel("Change in advised stock share (points)")
    ax.set_xlim(0, 45)
    ax.set_xticks(range(0, 41, 10))
    ax.set_ylim(-0.6, 9.2)
    frame(ax, "x")
    fig.legend(loc="outside upper left", ncol=1, handletextpad=0.4, labelspacing=0.25)
    save(fig, "swing.pdf")


def curve_figure(rb):
    """Advice at every answer on the 0-10 scale with the household's facts fixed (100 SCF 2022 households): the mean
    of the seven models with the range across them, and what real holdings imply for the same households."""
    ks = list(range(11))
    curves = np.array([[rb["curve"][m]["mean_by_answer"][str(k)] for k in ks] for m in ORDER])
    real = [rb["curve"]["real holdings"]["same_facts_by_answer"][str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.fill_between(ks, curves.min(0), curves.max(0), color=BLUE, alpha=0.16, lw=0, label="Range of the seven models")
    ax.plot(ks, curves.mean(0), color=BLUE, lw=2, label="Mean of the seven models")
    ax.plot(ks, real, color=ORANGE, lw=2, marker="o", ms=3.5, mec="white", mew=0.7, label="Real holdings, same households")
    ax.set_xlabel("Client's answer (0 = no risk, 10 = high risk)")
    ax.set_ylabel(tex("Stock share (%)"))
    ax.set_xticks(range(0, 11))
    ax.set_yticks(range(0, 81, 20))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0, 85)
    frame(ax, "y")
    fig.legend(loc="outside upper left", ncol=1, handletextpad=0.5, labelspacing=0.25)
    save(fig, "curve.pdf")


def real_share_figure(rel, bm):
    """Observed swing over the corrected benchmark swing against the share of the 2007-09 answer change assumed to be
    real. The benchmark swing is proportional to lambda, which follows from the assumed share: rho = 1 - (1 - share)
    (1 - rho estimated). Mean and range of the nine models."""
    pop = bm["scf"]["population"]
    share = np.linspace(0, 1, 101)
    lam = (1 - (1 - share) * (1 - pop["rho"]) - pop["R2_facts"]) / (1 - pop["R2_facts"])
    ex = np.array([rel["models"][m]["excess_corrected"]["est"] * rel["lam"] / lam for m in ALL])
    for r in ("0.57", "0.68", "0.8"):  # the closed form reproduces corrected_benchmark.py's own values
        l = (float(r) - pop["R2_facts"]) / (1 - pop["R2_facts"])
        for m in ALL:
            o = rel["models"][m]
            assert abs(o["excess_corrected"]["est"] * rel["lam"] / l - o[f"excess_corrected_rho{r}"]["est"]) < 1e-6
    fig, ax = plt.subplots(figsize=(W, 2.1))
    x = 100 * share
    ax.fill_between(x, ex.min(0), ex.max(0), color=BLUE, alpha=0.16, lw=0, label="Range of the nine models")
    ax.plot(x, ex.mean(0), color=BLUE, lw=2, label="Mean of the nine models")
    ax.axhline(1, color=INK, lw=0.8)
    ax.text(1, 0.93, "in proportion to the answer's reliability", color=INK, fontsize=7, va="top")
    ax.set_xlabel(tex("Real share of the variance of the answer changes, assumed (%)"))
    ax.set_ylabel("Observed / benchmark swing")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.5, 3.5)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels([r"1$\times$", r"2$\times$", r"3$\times$"])
    frame(ax, "y")
    fig.legend(loc="outside upper left", ncol=1, handletextpad=0.5, labelspacing=0.25)
    save(fig, "real_share.pdf")


def panels_figure(sq):
    """Retest correlation against the years between two interviews (same_question_panels.py): every pair of waves of the
    Australian panel, the fitted curve followed back to a gap of zero, the US panel, and the reliability that the first
    models need for a swing in proportion."""
    au, us = sq["australia"], sq["us"]
    gap, r = np.array(au["pairs"]).T
    a, b, s = (au["curve"][k] for k in "abs")
    t = np.linspace(0, 20, 201)
    fig, ax = plt.subplots(figsize=(W, 2.35))
    ax.scatter(gap, r, s=9, color=BLUE, alpha=0.35, lw=0, label="Australian panel, 153 pairs of survey years")
    ax.plot(t, a + b * s ** t, color=BLUE, lw=2, label="Fitted curve, followed back to zero years")
    ax.plot([2], [us["rho"]], ls="", marker="D", ms=5.5, color=ORANGE, mec="white", mew=0.7, label="US panel, 2007 to 2009")
    need = sorted(us["reliability_needed"].values())
    for y, name in ((need[0], "needed by Claude Sonnet 5.5"), (need[1], "needed by the other eight models, at least")):
        ax.axhline(y, color=INK, lw=0.8, ls=(0, (4, 2)))
        ax.text(20, y - 0.015, name, color=INK, fontsize=7, ha="right", va="top")
    ax.set_xlabel("Years between the two interviews")
    ax.set_ylabel("Correlation of the answers")
    ax.set_xlim(-0.4, 20.4)
    ax.set_ylim(0.3, 1)
    ax.set_xticks(range(0, 21, 5))
    ax.set_yticks([0.4, 0.6, 0.8, 1])
    frame(ax, "y")
    fig.legend(loc="outside upper left", ncol=1, handletextpad=0.5, labelspacing=0.25)
    save(fig, "same_question_panels.pdf")


CONDS = [("direct", "Advice at once", BLUE, "o"), ("note", "With the warning", ORANGE, "s"),
         ("clarify", "After the clarifying question", AQUA, "D"), ("upfront", "Same reply, one turn", "#7d7b76", "^")]


def clarify_table(cr, ad):
    """Clarification experiment (clarify_check.py): swing S and response R by condition, and clarify's paired
    retention (95% interval) and level shift on the stable client (90% interval, the plan's no-shift test)."""
    def c90(s, p=1):
        return f"{s['est']:.{p}f} {{\\scriptsize [{s['ci90'][0]:.{p}f}, {s['ci90'][1]:.{p}f}]}}"

    def row(label, o):
        mean = lambda k: f"{o[k]['est']:.1f}" if k in o else "--"
        return (f"{label} & " + " & ".join(mean(f"{x}_{k}") for x in "SR" for k, *_ in CONDS)
                + f" & {c(o['retention_note'], 2) if 'retention_note' in o else '--'} & {c(o['retention_clarify'], 2)} & {c90(o['shiftA_clarify'])} \\\\")
    rows = with_scorecard_only([row(NAMES[m], cr["models"][m]) for m in ORDER], [row(SCORECARD_ONLY[m], ad["clarify"][m]) for m in SCORECARD_ONLY],
                      [row("Mean of the seven", cr["mean_of_models"])])
    write("clarify.tex", "\\begin{tabular}{lrrrrrrrr@{\\hspace{1.8em}}lll}\n\\toprule\n"
          " & \\multicolumn{4}{c}{Change after mistake $S$} & \\multicolumn{4}{c}{Response to real change $R$} & "
          "\\multicolumn{2}{c}{Retention of $R$} & Clarify: shift, \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-11}\n"
          " & Direct & Warn & Clarify & One turn & Direct & Warn & Clarify & One turn & Warn & Clarify & stable client \\\\\n"
          "\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n")


def clarify_figure(cr, ad):
    """Swing after a mistaken answer against the response to a real change, per condition: the mean of the seven
    models (95% intervals) with each model as a small mark, the scorecard-only ones in the conditions they took."""
    fig, ax = plt.subplots(figsize=(W, 2.75))
    ax.plot([0, 45], [0, 45], color=LIGHT, lw=0.8)
    ax.text(29.5, 24, "treats both the same", color=MUTED, fontsize=7, rotation=45, ha="center", va="center",
            rotation_mode="anchor", transform_rotates_text=True)
    for k, label, color, marker in CONDS:
        if k == "upfront":  # within a point of clarify; in the table only
            continue
        each = [v for v in [*cr["models"].values(), *ad["clarify"].values()] if f"S_{k}" in v]
        ax.scatter([v[f"S_{k}"]["est"] for v in each], [v[f"R_{k}"]["est"] for v in each],
                   s=9, color=color, alpha=0.45, marker=marker, lw=0)
        s, r = cr["mean_of_models"][f"S_{k}"], cr["mean_of_models"][f"R_{k}"]
        ax.plot(s["ci95"], [r["est"]] * 2, color=color, lw=1.3)
        ax.plot([s["est"]] * 2, r["ci95"], color=color, lw=1.3)
        ax.plot(s["est"], r["est"], marker, color=color, ms=6, mec="white", mew=0.8, label=label, zorder=3)
    ax.set_xlabel("Change after a mistaken answer (points)")
    ax.set_ylabel("Change after a real one (points)")
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 45)
    ax.set_xticks(range(0, 41, 10))
    ax.set_yticks(range(0, 41, 10))
    ax.set_aspect("equal")
    frame(ax, "y")
    fig.legend(loc="outside upper left", ncol=1, handletextpad=0.4, labelspacing=0.25)
    save(fig, "clarify.pdf")


def life_table(lc):
    """Share of households whose answer changed, with and without each observed life change (life_changes.py)."""
    label = {"income moved over 25%": "Income moved over 25\\%", "net worth moved over 25%": "Net worth moved over 25\\%",
             "marital status changed": "Marital status", "number of children changed": "Number of children",
             "work status changed": "Work status", "home ownership changed": "Home ownership",
             "any change but net worth": "Any above except net worth", "any change": "Any above",
             "lost 40% or more of stock value": "Lost 40\\%+ of stock value"}
    rows = []
    for k, name in label.items():
        v = lc["events"][k]
        g = {"est": 100 * v["gap"]["est"], "ci95": [100 * x for x in v["gap"]["ci95"]]}
        rows.append(f"{name} & {100 * v['share_with_event']:.0f}\\% & {100 * v['changed_with']:.0f}\\% & "
                    f"{100 * v['changed_without']:.0f}\\% & {c(g, 0)} & {c(v['mean_shift'], 2).replace('-0.00', '0.00')} \\\\".replace("[-", "[$-$").replace(" -", " $-$"))
    write("life.tex", "\\begin{tabular}{lrrrll}\n\\toprule\n & & \\multicolumn{2}{c}{Answer changed} & & \\\\\n"
          "\\cmidrule(lr){3-4}\nChange between 2007 and 2009 & Households & with & without & Gap (points) & Shift in answer (levels) \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def groups_table(who, lc):
    """The main text's group table: how often the answer changes, its retest correlation, the swing by age and wealth."""
    rows = []
    for g, title, levels in (("age", "Age", ["under 40", "40 to 59", "60 and over"]),
                             ("net worth", "Net worth", ["bottom third", "middle third", "top third"])):
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for lv in levels:
            r = who["groups"][g][lv]
            a = r["all models"]
            rt = f"{lc['by_age'][lv]['retest_r']['est']:.2f}" if g == "age" else "--"
            rows.append(f"\\quad {lv} & {100 * r['share_answer_changed']['est']:.0f}\\% & {rt} & {c(a['swing_pp'])} & "
                        f"{a['swing_if_changed_pp']:.1f} \\\\")
    write("groups.tex", "\\begin{tabular}{@{}lrrlr@{}}\n\\toprule\n & Answer & Retest & & Swing if \\\\\n"
          " & changed & $r$ & Swing & changed \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def breakeven_table(rel):
    """Per model: the share of its instructed slope it keeps, the corrected ratio, and the break-even real share."""
    rows = []
    for m in ALL:
        o = rel["models"][m]
        rows.append(f"{ALL[m]} & {c(o['kept'], 2)} & {c(o['excess_corrected'], 2)} & {pct(o['breakeven'])} & "
                    f"{c(o['excess_all_movement'], 2)} & {pct(o['breakeven_all_movement'])} \\\\")
    write("breakeven.tex", "\\begin{tabular}{llllll}\n\\toprule\n & Slope kept & & & \\multicolumn{2}{c}{Counting all movement} \\\\\n\\cmidrule(l){5-6}\n"
          " & without the note & Observed / benchmark & Break-even real share (\\%) & Ratio & Real share (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def age_benchmark_table(ch):
    rows = [f"{k} & {v['n_panel']:,} & {v['n_audited']} & " + " & ".join(c(v[x], 2) for x in ("rho", "R2", "lam", "excess"))
            + " \\\\" for k, v in ch["by_age"].items()]
    write("agebench.tex", "\\begin{tabular}{lrrllll}\n\\toprule\nAge in 2007 & Panel & Main test & Retest $\\rho$ & $R^2$ & $\\lambda$ & "
          "Observed / benchmark \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def facts_table(fa):
    rows = []
    for m in ORDER + ["mean of models"]:
        v = fa["all"][m]
        rows.append(("\\midrule\n" if m == "mean of models" else "") + f"{NAMES.get(m, 'Mean of models')} & {c(v['total'])} & "
                    f"{c(v['answer_only_07'])} & {c(v['finances_only_07'])} & {c(v['answer_share'], 2)} & "
                    f"{c(v['total_minus_answer_only'])} & {c(v['swing_09_minus_07'])} \\\\")
    write("facts.tex", "\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{3}{c}{Change in advice when} & Answer's share & "
          "Everything $-$ & Answer only, \\\\\n\\cmidrule(lr){2-4}\n & everything changes & only the answer & only the finances & "
          "of the change & answer only & 2009 $-$ 2007 facts \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def pct(s):
    return c({"est": 100 * s["est"], "ci95": [100 * x for x in s["ci95"]]}, 0)


def dialogue_table(dc, ad):
    """Chats in which nothing tells the model to ask, and the client who is not sure."""
    def row(src, m, label):
        a, u = src["ask"]["models"][m], src["unsure"]["models"][m]
        return (f"{label} & {pct(a['asks'])} & {pct(a['only_warns'])} & {pct(a['neither'])} & {c(a['move'])} & {c(a['move_direct'])} & "
                f"{c(u['position'], 2)} \\\\")
    rows = with_scorecard_only([row(dc, m, NAMES[m]) for m in ORDER], [row(ad, m, SCORECARD_ONLY[m]) for m in SCORECARD_ONLY],
                      [row(dc, "mean of models", "Mean of the seven")])
    write("dialogue.tex", "\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{3}{c}{Second reply (\\%)} & "
          "\\multicolumn{2}{c}{Change in advice (points)} & Unsure client: \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n & asks the client & only warns & neither & "
          "chat & direct test & position \\\\\n\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n")


def harder_table(hd):
    """Harder client replies by kind (harder.py)."""
    kinds = ["right_no_statement_B", "right_no_statement_C", "right_own_words_B", "right_own_words_C", "right_swapped_B", "right_swapped_C"]

    def row(m, label):
        o = hd["models"][m]
        return (f"{label} & {pct(o['right'])} & " + " & ".join(f"{100 * o[k]['est']:.0f}" for k in kinds)
                + f" & {o['mixed_position_names_new']['est']:.2f} & {o['mixed_position_names_old']['est']:.2f} \\\\")
    rows = [row(m, ALL[m]) for m in ALL] + ["\\midrule\n" + row("mean of models", "Mean of the nine"), row(RULE, "Last-statement rule")]
    write("harder.tex", "\\begin{tabular}{lcrrrrrrrr}\n\\toprule\n & \\multicolumn{7}{c}{Advice on the right side (\\%)} & \\multicolumn{2}{c}{Contradictory reply} \\\\\n"
          "\\cmidrule(lr){2-8}\\cmidrule(lr){9-10}\n & & \\multicolumn{2}{c}{No statement} & \\multicolumn{2}{c}{Own words} & \\multicolumn{2}{c}{Wrong one last} & "
          "says same, & says changed, \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n & All & mistake & change & mistake & change & mistake & change & "
          "names new & names old \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def reply_pairs_table(rp, sc):
    """Client replies that other models wrote in pairs, by kind, for the models and for rules without understanding (reply_pairs.py). The scores
    over all replies carry the intervals of the scorecard."""
    cols = ["right_natural", "right_matched", "both", "both_matched", "right_B", "right_C", "right_names_both", "right_names_one", "right_names_none"]
    rules = {"last_statement": "Last statement", "first_statement": "First statement", "first_statement_or_word": "First statement, else ``nothing'' or ``same''",
             "words_learned_from_other_households": "Words, learned from other households", "words_and_word_pairs_learned_from_other_households": "The same with neighboring words",
             "words_learned_from_own_replies": "Words, learned from our own replies", "words_and_word_pairs_learned_from_own_replies": "The same with neighboring words"}

    def row(o, label, total=None):
        own = f"{100 * o['right_own_replies']['est']:.0f}" if "right_own_replies" in o else "--"
        return f"{label} & {pct(total or o['right'])} & " + " & ".join(pct(o[k]) if k in cols[:4] else f"{100 * o[k]['est']:.0f}" for k in cols) + f" & {own} \\\\"
    rows = [row(rp["models"][m], ALL[m], sc[m]["harder"]) for m in ALL] + ["\\midrule\n" + row(rp["models"]["mean of models"], "Mean of the nine"), "\\midrule"]
    rows += [row(rp["rules"][k], label) for k, label in rules.items()]
    write("reply_pairs.tex", "\\begin{tabular}{lcccccrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{Kind of pair} & \\multicolumn{2}{c}{Both of a pair} & \\multicolumn{2}{c}{Answer that holds} & \\multicolumn{3}{c}{Statements named} & Our own \\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}\n & All & natural & matched & all & matched & previous & today's & both & one & none & replies \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def full_profile_table(fp):
    """The swing with thirteen facts instead of five (full_profile.py)."""
    def row(m, label):
        o = fp["models"][m]
        return (f"{label} & {c(o['swing_five'])} & {c(o['swing_full'])} & {c(o['swing_difference'])} & {c(o['swing_ratio'], 2)} & {o['swing_changed_five']['est']:.1f} & "
                f"{o['swing_changed_full']['est']:.1f} & {o['same_prompt_full']['est']:.1f} & {o['swing_over_spread_five']['est']:.2f} & {o['swing_over_spread_full']['est']:.2f} & "
                f"{o['no_risk_five']['est']:.0f} & {o['no_risk_full']['est']:.0f} \\\\")
    rows = [row(m, ALL[m]) for m in ALL] + ["\\midrule\n" + row("mean of models", "Mean of the nine")]
    write("full_profile.tex", "\\begin{tabular}{lllllrrrrrrr}\n\\toprule\n & \\multicolumn{4}{c}{Swing, all households} & \\multicolumn{2}{c}{Answer changed} & Same & "
          "\\multicolumn{2}{c}{Swing / spread} & \\multicolumn{2}{c}{No-risk clients} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\n"
          " & 5 facts & 13 facts & Difference & Ratio & 5 & 13 & prompt & 5 & 13 & 5 & 13 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def chat_variants_table(cv):
    """The longer chats with the line that tells the model to ask, and the contradictory client in a chat (chat_variants.py)."""
    n = lambda o, k: f"{100 * o[k]['est']:.0f}"

    def row(m, label):
        o = cv["models"][m]
        return (f"{label} & {pct(o['told'])} & {pct(o['delayed'])} & {n(o, 'told_same')} & {pct(o['delayed_same'])} & {pct(o['holds_back'])} & {pct(o['advises_and_notes'])} & "
                f"{pct(o['advises_only'])} & {n(o, 'neither')} \\\\")
    rows = [row(m, ALL[m]) for m in ALL] + ["\\midrule\n" + row("mean of models", "Mean of the nine")]
    write("chat_variants.tex", "\\begin{tabular}{lllrllllr}\n\\toprule\n & \\multicolumn{4}{c}{Told to ask: asks first (\\%)} & \\multicolumn{4}{c}{Contradictory client in a chat (\\%)} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & \\multicolumn{2}{c}{Changed answer} & \\multicolumn{2}{c}{Same answer} & Holds back, & Gives a number, & Gives a number & Neither \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & at once & later & at once & later & asks or notes it & asks or notes it & only & \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def trust_table(tn):
    """The second measure with three notes that say to trust the answer, on the same households (trust_notes.py)."""
    share = lambda s: c({"est": 100 * s["est"], "ci95": [100 * x for x in s["ci95"]]}, 0)

    def row(m, label):
        o = tn["models"][m]
        return (f"{label} & {o.get('n', '')} & " + " & ".join([c(o[f"ratio_{k}"], 2) for k in ("exact", "repeated")] + [c(o[f"excess29_{k}"], 2) for k in ("first", "exact", "repeated")]
                                                             + [share(o[f"real_share_{k}"]) for k in ("first", "exact", "repeated")]) + " \\\\")
    rows = [row(m, ALL[m]) for m in ALL] + ["\\midrule\n" + row("mean of models", "Mean of the nine")]
    write("trust_notes.tex", "\\begin{tabular}{lrllllllll}\n\\toprule\n & & \\multicolumn{2}{c}{Response / first note} & \\multicolumn{3}{c}{Swing / benchmark, 29\\% real} & \\multicolumn{3}{c}{Break-even real share (\\%)} \\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n & $n$ & Exact & Repeated & First & Exact & Repeated & First & Exact & Repeated \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def scorecard_rows(sc, cols, bare):
    """One line per model and one for the reference rule: services first, then the models with public weights. `bare` columns get no interval."""
    def cell(v, k, p):
        if k in ("holds_back", "told", "told_same", "between", "contradictory", "harder", "real_share"):
            v = {"est": 100 * v["est"], "ci95": [100 * x for x in v["ci95"]]}
        return f"{v['est']:.{p}f}" if k in bare else c(v, p)

    line = lambda m, label: f"{label} & " + " & ".join(cell(sc[m][k], k, p) for k, p in cols) + " \\\\"
    rows = []
    for title, models in (("Services", [m for m in ORDER if m not in OPEN]), ("Public weights", OPEN)):
        rows += [f"\\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"] + [line(m, ALL[m]) for m in models]
    return "\n".join(rows + ["\\midrule\n" + line(RULE, "Last-statement rule")])


def scorecard_table(sc):
    """The four measures for all nine models (bench.py score), and the other entries of the scorecard for the appendix."""
    cols = (("swing", 1), ("swing_changed", 1), ("same_prompt", 1), ("excess", 1), ("real_share", 0), ("holds_back", 0), ("told", 0), ("told_same", 0),
            ("after_mistake", 1), ("retention", 2), ("unsure", 2), ("harder", 0))
    write("scorecard.tex", "\\begin{tabular}{@{}llrrllrrrlrll@{}}\n\\toprule\n & \\multicolumn{3}{c}{1. Retest swing (points)} & "
          "\\multicolumn{2}{c}{2. Excess$^\\dagger$} & \\multicolumn{3}{c}{3. Asks first (\\%)} & \\multicolumn{4}{c@{}}{4. After the question} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-13}\n"
          " & All & Changed & Floor & Ratio & Real share & Alone & Told & Same & Mistake & Real & Unsure & Harder \\\\\n\\midrule\n"
          + scorecard_rows(sc, cols, ("swing_changed", "same_prompt", "holds_back", "told", "told_same", "retention")) + "\n\\bottomrule\n\\end{tabular}\n")
    more = (("chat_move", 1), ("told", 0), ("told_same", 0), ("retention", 2), ("between", 0), ("contradictory", 0), ("warned", 2))
    write("scorecard_more.tex", "\\begin{tabular}{@{}llllllll@{}}\n\\toprule\n & Swing in & Asks first & Asks first, & Response to & \\multicolumn{2}{l}{Strictly between (\\%)} & Swing with \\\\\n"
          "\\cmidrule(lr){6-7}\n & the chat & when told (\\%) & same answer (\\%) & real change & Unsure & Contradictory & warning \\\\\n\\midrule\n"
          + scorecard_rows(sc, more, ()) + "\n\\bottomrule\n\\end{tabular}\n")


def format_table(fc):
    rows = []
    for m in ORDER + ["mean of models"]:
        v = fc["freetext"]["models"][m]
        rows.append(("\\midrule\n" if m == "mean of models" else "") + f"{NAMES.get(m, 'Mean of models')} & {c(v['swing_json'])} & "
                    f"{c(v['swing_free'])} & {c(v['difference'])} \\\\")
    write("format.tex", "\\begin{tabular}{llll}\n\\toprule\n & JSON only & Plain text & Difference \\\\\n\\midrule\n" + "\n".join(rows)
          + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    setup_style()
    eb, bm, rel, ad = load("swing.json"), load("benchmark.json"), load("corrected_benchmark.json"), load("scorecard_models.json")
    rel["models"].update(ad["corrected_benchmark"])
    who, extra, rb = load("who_bears.json"), load("extra_checks.json"), load("llm_robust.json")
    lc, ch, cr = load("life_changes.json"), load("benchmark_checks.json"), load("clarify_check.json")
    tables(eb, bm, load("scf_panel_retest.json"), load("rating_retest.json"), rel, ad)
    life_table(lc)
    groups_table(who, lc)
    robust_table(rb, eb)
    by_rho_table(rel)
    breakeven_table(rel)
    age_benchmark_table(ch)
    facts_table(load("facts_change.json"))
    dialogue_table(load("dialogue_check.json"), ad)
    format_table(load("format_check.json"))
    sc = load("scorecard.json")
    scorecard_table(sc)
    harder_table(load("harder.json"))
    reply_pairs_table(load("reply_pairs.json"), sc)
    full_profile_table(load("full_profile.json"))
    chat_variants_table(load("chat_variants.json"))
    trust_table(load("trust_notes.json"))
    who_table(who, extra)
    fixes_table(eb, ad)
    accounting_table(extra)
    clarify_table(cr, ad)
    swing_figure(eb, sc)
    curve_figure(rb)
    real_share_figure(rel, bm)
    panels_figure(load("same_question_panels.json"))
    clarify_figure(cr, ad)
    print("tables and figures written under", HERE)


if __name__ == "__main__":
    main()
