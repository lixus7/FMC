"""Rebuild the main tables of the paper from the raw scores in results/.

    python paper/tables.py                         all tables
    python paper/tables.py main corrections        some of them
    python paper/tables.py --results my_results    your own runs, from `benchmark/run.py collect`

The self-check is applied here, from the stored validation scores, so its margin and confidence can be changed.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIGH = ["Diffusion-TS", "TransFusion (v)", "PaD-TS", "TransFusion (x0)"]
FAMILIES = HIGH + ["Conv", "DDPM"]


def read(name):
    path = args.results / name
    if not path.exists():
        path = ROOT / "results" / name
        print(f"note: {name} is not in {args.results}, the scores of the paper are used")
    with open(path) as f:
        return list(csv.DictReader(f))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def geomean(values):
    return math.exp(mean(math.log(v) for v in values))


def show(title, head, rows, note=""):
    rows = [[f"{v:.2f}" if isinstance(v, float) else str(v) for v in r] for r in rows]
    w = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(v.ljust(k) if i == 0 else v.rjust(k) for i, (v, k) in enumerate(zip(r, w)))
    print(f"\n{title}\n{line(head)}\n" + "-" * (sum(w) + 2 * len(w) - 2))
    print("\n".join(line(r) for r in rows) + (f"\n{note}" if note else ""))


# ------------------------------------------------------------------------------------------------ settings
def per_model(name):
    """Mean C-FID over the sampling seeds, as scores[data set, family][model seed][sampler]."""
    runs = defaultdict(list)
    for r in read(f"{name}_runs.csv"):
        runs[r["data_set"], r["family"], r["model_seed"], r["sampler"]].append(float(r["cfid"] or "inf"))
    out = defaultdict(lambda: defaultdict(dict))
    for (d, f, m, s), v in runs.items():
        out[d, f][m][s] = mean(v)
    return out


def per_setting(name, checked):
    """C-FID per setting. `checked` maps a new name to (samplers the self-check may choose from, the solver it falls back to)."""
    passed = defaultdict(dict)
    for r in read(f"{name}_check.csv"):
        c, base, share = float(r["cfid"]), float(r["cfid_unipc"]), float(r["bootstrap_share"] or 0)
        if c < (1 - args.margin) * base and share >= args.confidence:
            passed[r["data_set"], r["family"], r["model_seed"]][r["sampler"]] = c
    out, kept = {}, {}
    for setting, models in per_model(name).items():
        out[setting] = {s: mean(m[s] for m in models.values()) for s in next(iter(models.values()))}
        for new, (options, solver) in checked.items():
            chosen = {}
            for seed in models:
                p = {s: c for s, c in passed[(*setting, seed)].items() if s in options}
                chosen[seed] = min(p, key=p.get) if p else solver
            out[setting][new] = mean(models[seed][s] for seed, s in chosen.items())
            kept[(*setting, new)] = sum(s != solver for s in chosen.values())
    return out, kept


def families(ratio, scores):
    """Geometric means of ratio(setting) per family and over all of them, nan for a family without runs."""
    groups = [[k for k in scores if k[1] == f] for f in FAMILIES] + [list(scores)]
    return [geomean(ratio(k) for k in keys) if keys else math.nan for keys in groups]


# ------------------------------------------------------------------------------------------------ tables
def main_table():
    """Table 1 and its full version in the appendix."""
    real = {r["data_set"]: float(r["real_cfid"]) for r in read("data_sets.csv")}
    b, _ = per_setting("benchmark", {f"FMC {n}": ([f"fmc_{n}"], f"unipc_{n}") for n in (20, 8)})
    h, _ = per_setting("heldout", {"FMC": (["fmc_20"], "unipc_20"), "FMC+": (["fmc_20", "fmc_final_20"], "unipc_20"),
                                   "final map": (["final_20"], "unipc_20")})
    left = {s: families(lambda k, s=s: b[k][s] / real[k[0]], b) for s in
            ("ancestral", "ddim_full", "ddim_20", "dpmpp_20", "unipc_20", "FMC 20", "unipc_8", "FMC 8")}
    right = {s: families(lambda k, s=s: h[k][s] / h[k]["unipc_20"], h) for s in ("final map", "FMC", "FMC+")}
    names = FAMILIES + ["All families"]
    cut = lambda a, b: "" if math.isnan(a) else f"{100 * (1 - a / b):.0f}%"
    show("Table 1. C-FID, geometric mean over eleven data sets, lower is better",
         ["Family", "DDIM, T steps", "UniPC 20", "+ FMC", "Reduction", "UniPC 8", "+ FMC", "Reduction", "| Held-out: + FMC", "+ FMC+", "Reduction"],
         [[n, left["ddim_full"][i], left["unipc_20"][i], left["FMC 20"][i], cut(left["FMC 20"][i], left["unipc_20"][i]), left["unipc_8"][i],
           left["FMC 8"][i], cut(left["FMC 8"][i], left["unipc_8"][i]), right["FMC"][i], right["FMC+"][i], cut(right["FMC+"][i], 1)]
          for i, n in enumerate(names)],
         "Benchmark models relative to real data, held-out models relative to UniPC with 20 network evaluations.")
    show("Table 11. All samplers", ["Family", *left, *(f"| {s}" if s == "final map" else s for s in right)],
         [[n, *(v[i] for v in left.values()), *(v[i] for v in right.values())] for i, n in enumerate(names)])
    return left, right


def heldout_table():
    """Table 12: every setting of the held-out models."""
    h, kept = per_setting("heldout", {"FMC": (["fmc_20"], "unipc_20"), "FMC+": (["fmc_20", "fmc_final_20"], "unipc_20"),
                                      "final map": (["final_20"], "unipc_20")})
    show("Table 12. C-FID of the held-out models", ["Setting", "UniPC", "FMC", "Final map", "FMC+", "Models calibrated by FMC+"],
         [[f"{d}, {f}"] + [f"{h[d, f][s]:.4g}" for s in ("unipc_20", "FMC", "final map", "FMC+")] + [kept[d, f, "FMC+"]] for d, f in h])
    return h


def corrections_table():
    """Table 5: six training-free corrections with parameters from the self-check, and with the best parameters on test data."""
    b, kept = per_setting("benchmark", {"FMC": (["fmc_20"], "unipc_20"), "FMC+": (["fmc_20", "fmc_final_20"], "unipc_20")})
    chosen, best, kept_first = defaultdict(list), {}, {}
    for r in read("corrections_selected.csv"):
        k = r["data_set"], r["family"], r["correction"]
        chosen[k].append(float(r["test_cfid"]))
        kept_first.setdefault(k, r["selected"] == "1")
    for r in read("corrections_all_configurations.csv"):
        k = r["data_set"], r["family"], r["correction"]
        best[k] = min(best.get(k, b[k[:2]]["unipc_20"]), float(r["cfid"] or "inf"))
    for k in best:                                                # as in the paper, the choice of the self-check competes as
        if kept_first[k]:                                         # well where it keeps a correction for the first model
            best[k] = min(best[k], mean(chosen[k]))
    rows, high, won = [], [k for k in b if k[1] in HIGH], [k for k in b if kept[(*k, "FMC")] == 3]
    ratio = lambda value, keys: geomean(value(k) / b[k]["unipc_20"] for k in keys)
    for c in ("epsilon_scaling", "time_shift", "manifold_constraint", "frequency_regulation", "spectral_correction", "spectral_alignment"):
        value = lambda k: mean(chosen[(*k, c)])
        rows.append([c.replace("_", " ").capitalize(), ratio(value, b), ratio(value, high), ratio(lambda k: best[(*k, c)], b),
                     sum(b[k]["FMC"] < value(k) for k in won), sum(b[k]["FMC+"] < value(k) for k in won)])
    for m in ("FMC", "FMC+"):
        rows.append([m, ratio(lambda k: b[k][m], b), ratio(lambda k: b[k][m], high), "", "", ""])
    show("Table 5. C-FID relative to UniPC, lower is better",
         ["Method", "All 66 settings", "High bias", "Oracle", f"FMC wins (of {len(won)})", "FMC+ wins"], rows,
         "The first two columns use the parameters that the self-check picks per model. Oracle picks the parameters on"
         "\ntest data. The final map of FMC+ was chosen on these models.")
    return rows


def published_table():
    """Tables 8 and 9: the data sets and metrics of the PaD-TS and TransFusion papers."""
    rows, r = [], read("published_benchmarks.csv")
    for b, metric in (("PaD-TS", "vds"), ("TransFusion", "long_discriminative")):
        for d in dict.fromkeys(x["data_set"] for x in r if x["benchmark"] == b):
            s = {x["sampler"]: x for x in r if (x["benchmark"], x["data_set"]) == (b, d)}
            for x in ("public", "public, dropout active", "unipc_20", "fmc_20", "fmc+_20"):
                if x in s:
                    rows.append([f"{b}, {d}", x, s[x]["nfe"], f"{float(s[x]['cfid']):.4f}", f"{float(s[x][metric]):.4f}"])
    show("Tables 8 and 9. Published benchmarks, lower is better", ["Setting", "Sampler", "NFE", "C-FID", "Metric of the paper"], rows,
         "The metric is the value distribution shift for PaD-TS and the long-sequence discriminative score for TransFusion.")
    return rows


def ablation_table():
    """Table 10: variants of the calibration on the development models."""
    c = defaultdict(dict)
    for r in read("ablation.csv"):
        c[r["variant"]][r["data_set"], r["family"]] = float(r["cfid"])
    base, full = c["unipc_20"], c["ddim_full"]
    rows = [[v.replace("_", " "), geomean(x[k] / base[k] for k in base), sum(x[k] > 1.05 * base[k] for k in base), sum(x[k] < full[k] for k in base)]
            for v, x in c.items() if v not in ("unipc_20", "ddim_full")]
    show("Table 10. Ablations, C-FID relative to UniPC with 20 network evaluations", ["Variant", "C-FID", "Settings above 1.05", "Below full length"],
         sorted(rows, key=lambda r: r[1]), "The reference uses four frequency bands. bands_all is FMC.")
    return rows


TABLES = dict(main=main_table, heldout=heldout_table, corrections=corrections_table, published=published_table, ablation=ablation_table)
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("tables", nargs="*", metavar="TABLE", help=f"any of {', '.join(TABLES)}")
parser.add_argument("--results", type=Path, default=ROOT / "results")
parser.add_argument("--margin", type=float, default=0.05)
parser.add_argument("--confidence", type=float, default=0.95)
args = parser.parse_args([])

if __name__ == "__main__":
    args = parser.parse_args()
    for name in args.tables or TABLES:
        TABLES[name]()
