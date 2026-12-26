"""Turn the result files in results/diffusion/ into LaTeX tables for Report.tex.
Run from the project root: python report/assignment4/make_tables.py"""
import json
import re
from pathlib import Path

RES = Path("results/diffusion")
OUT = Path("report/assignment4/tables")
OUT.mkdir(exist_ok=True)


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def ur(text):
    """Urdu text for LaTeX. A run of masks [MASK:n] is shown as a small grey box with n in it."""
    text = text.replace("…", "...")  # the Nastaliq font has no ellipsis glyph
    text = text.replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
    text = text.replace("_", "\\_").replace("$", "\\$").replace("[", "{[}").replace("]", "{]}")
    text = re.sub(r"\{\[\}MASK:(\d+)\{\]\}", r"\\mbox{\\gap{\1}}", text)
    return f"\\ur{{{text}}}"


def save(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def experiments():
    e = load("experiments.json")
    rows = []
    for schedule, levels in e["schedule"].items():
        for r in levels:
            rows.append(f"{schedule} & {100 * r['level']:.0f}\\% & {r['t']} & {r['loss']:.3f} & {r['top1']:.2f} & {r['top5']:.2f} \\\\")
        rows.append("\\midrule")
    save("schedule.tex", rows[:-1])

    save("corruption.tex", [f"{100 * r['level']:.0f}\\% & {r['t']} & {r['loss']:.3f} & {r['top1']:.2f} & {r['top5']:.2f} \\\\"
                            for r in e["corruption"]])

    def gen(results):
        return [f"{k} & {r['accuracy']:.2f} & {r['bleu']:.2f} & {r['rouge_l']:.2f} & {r['free_distinct1']:.1f} & "
                f"{r['free_distinct2']:.1f} & {r['free_gpt_loss']:.2f} & {r['seconds']:.2f} \\\\" for k, r in results.items()]
    save("steps.tex", gen(e["steps"]))
    save("strategy.tex", gen(e["strategy"]))
    r = e["real_text"]
    save("real_text.tex", [f"\\newcommand{{\\realDone}}{{{r['distinct1']:.1f}}}",
                           f"\\newcommand{{\\realDtwo}}{{{r['distinct2']:.1f}}}",
                           f"\\newcommand{{\\realGPT}}{{{r['gpt_loss']:.2f}}}"])


def comparison():
    c = load("comparison.json")
    res, extra = c["results"], c["extra"]
    g, d16, d64 = res["MiniGPT"], res["DiffusionLM, 16 steps"], res["DiffusionLM, 64 steps"]
    dev = extra["device"]

    def row(label, key, fmt="{:.2f}"):
        return f"{label} & " + " & ".join(fmt.format(x[key]) for x in (g, d16, d64)) + " \\\\"

    lines = [
        f"Parameters & {extra['minigpt_parameters']:,} & \\multicolumn{{2}}{{c}}{{{extra['diffusion_parameters']:,}}} \\\\",
        f"Training time & {extra['minigpt_minutes']} min (RTX 5070 Ti) & \\multicolumn{{2}}{{c}}{{{extra['diffusion_minutes']} min (Radeon Pro 5300M)}} \\\\",
        "\\midrule",
        row("BLEU-4", "bleu"), row("ROUGE-L", "rouge_l"), row("Distinct-1", "distinct1", "{:.1f}"),
        row("Distinct-2", "distinct2", "{:.1f}"), row("MiniGPT loss of the output", "gpt_loss"),
        "\\midrule",
        row("Forward passes", "passes", "{:.0f}"),
    ]
    for device, name in [(dev, "GPU"), ("cpu", "CPU")]:
        if device in g:
            lines.append(f"Latency, {name} (ms) & " + " & ".join(f"{x[device]['latency_ms']:.0f}" for x in (g, d16, d64)) + " \\\\")
            lines.append(f"Characters / second, {name} & "
                         + " & ".join(f"{x[device]['chars_per_second']:.0f}" for x in (g, d16, d64)) + " \\\\")
    lines += ["\\midrule",
              f"Masked-token accuracy (test) & n/a & \\multicolumn{{2}}{{c}}{{{extra['masked_accuracy']:.2f}\\%}} \\\\",
              f"Constraint satisfaction & n/a & \\multicolumn{{2}}{{c}}{{{extra['constraints_kept']['confidence']:.0f}\\%}} \\\\"]
    save("comparison.tex", lines)

    names = list(c["samples"])
    ex = []
    for i in range(len(c["samples"]["MiniGPT"])):
        ex.append(f"\\medskip\\noindent\\textbf{{Prompt {i + 1}}}\\par\\nopagebreak")
        prompt = re.search(rf"\*\*Prompt {i + 1}:\*\* (.*)", (RES / "comparison.md").read_text(encoding="utf-8")).group(1)
        ex.append(f"\\begin{{urdu}}{ur(prompt)} ...\\end{{urdu}}\\par")
        for n in names:
            ex.append(f"\\textit{{{n}:}}\\par\\nopagebreak\\begin{{urdu}}{ur(c['samples'][n][i])}\\end{{urdu}}\\par")
    save("comparison_examples.tex", ex)


def traces():
    t = load("traces.json")
    for strategy, steps in t.items():
        lines = []
        for s in steps:
            conf = [c for i, c in zip(s["ids"], s["confidence"]) if i != 2000]
            lines.append(f"{s['step']} & {s['t']} & {s['masks_left']} & {sum(conf) / len(conf):.3f} & {s['revised']} & "
                         f"{1000 * s['seconds']:.0f} & {ur(s['text'])} \\\\")
        save(f"trace_{strategy}.tex", lines)


def challenges():
    c = load("challenges.json")
    for name, examples in c.items():
        lines = []
        for i, e in enumerate(examples, 1):
            lines.append(f"\\item[{i}.] \\textit{{Input}}\\par\\nopagebreak\\begin{{urdu}}{ur(e['input'])}\\end{{urdu}}\\par")
            lines.append(f"\\textit{{Output}}\\par\\nopagebreak\\begin{{urdu}}{ur(e['output'])}\\end{{urdu}}\\par")
            if "original" in e:
                lines.append(f"\\textit{{Original}} ({e['correct']} of {e['masked']} hidden tokens recovered)"
                             f"\\par\\nopagebreak\\begin{{urdu}}{ur(e['original'])}\\end{{urdu}}\\par")
        key = name.split()[0].lower()
        save(f"challenge_{key}.tex", lines)


def forward_demo():
    text = (RES / "forward_demo.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+)% \| `(\[.*?\])` \| `(.*?)` \| (.*?) \|$", text, re.M)
    lines = []
    for level, ids, pieces, decoded in rows:
        ids = ids.replace("2000", "\\textbf{M}")
        lines.append(f"{level}\\% & \\footnotesize\\texttt{{{ids}}} \\\\")
    save("masking_levels.tex", lines)
    frac = re.findall(r"^\| (\d+)% \| ([\d.]+)% \| ([\d.]+)% \| ([\d.]+)% \| (\d+) \|$", text, re.M)
    save("masking_fractions.tex", [f"{a}\\% & {b}\\% & {c}\\% & {d}\\% & {e} \\\\" for a, b, c, d, e in frac])


experiments()
comparison()
traces()
challenges()
forward_demo()
print("tables written to", OUT)
