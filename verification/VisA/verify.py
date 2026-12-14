"""Recalculate VisA results from archived image scores. Uses only Python's standard library."""
import csv
import hashlib
import json
import math
import re
import statistics as stats
from collections import defaultdict
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "configs" / "corit_v31_frozen.json"
METHODS = {
    "def_full": "Legacy v1 (same protocol)",
    "sel_app": "Appearance Only",
    "sel_str": "Structure Only",
    "sel_nocf": "Dual Fusion (no conflict)",
    "sel_full": "CORIT-AD Full",
    "pc1_k1_max": "PatchCore (1%, 1024-d)",
}
METRICS = ("auroc", "ap", "tpr5", "fpr90")
HEADERS = ("AUROC", "AP", "TPR@5%FPR", "FPR@90%TPR")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rank_metrics(labels, scores):
    """Return AUROC, AP, TPR at 5% FPR and FPR at 90% TPR, grouping tied scores."""
    p, n = sum(labels), len(labels) - sum(labels)
    check(p > 0 and n > 0 and len(labels) == len(scores), "Invalid class counts")
    check(all(math.isfinite(x) for x in scores), "Nonfinite score")
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    auc = ap = tpr5 = 0.0
    fpr90 = 1.0
    for _, group in groupby(ordered, key=lambda pair: pair[0]):
        positives = [y for _, y in group]
        added = sum(positives)
        negatives = len(positives) - added
        auc += negatives * (tp + added / 2) / (n * p)
        tp += added
        fp += negatives
        ap += (added / p) * tp / (tp + fp)
        if fp * 20 <= n:
            tpr5 = tp / p
        if tp * 10 >= 9 * p:
            fpr90 = min(fpr90, fp / n)
    return (auc, ap, tpr5, fpr90)


def softplus(x):
    return max(0.0, x) + math.log1p(math.exp(-abs(x)))


def main():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    params = cfg["selected_model"]
    seeds = cfg["seeds"]
    check(seeds == [42, 43, 44, 45, 46] and cfg["input_resolution"] == 320, "Protocol")
    records = read_csv("run_records.csv")
    runs = {(int(r["seed"]), r["category"]): r for r in records}
    cats = sorted({c for _, c in runs})
    check(len(cats) == 12 and len(runs) == len(records) == 60, "Run coverage")
    log = (HERE / "final_wrn50_visa.log").read_text()
    done = re.findall(r"FINAL_DONE wide_resnet50_2 visa/(\S+) (\d+) ", log)
    check(len(done) == 60 and {(int(s), c) for c, s in done} == set(runs), "Completion log")
    raw = read_csv("category_metrics.csv")
    ref = {(int(r["seed"]), r["group"], r["variant"]): r for r in raw}
    check(len(ref) == len(raw) == 360, "Metric coverage")
    expected = read_csv("per_seed.csv")
    by_seed = {(int(r["Seed"]), r["Variant"]): r for r in expected}
    check(len(by_seed) == len(expected) == 40, "Seed summaries")
    across = defaultdict(list)
    test_labels = {}
    print("Seed   AUROC       AP    TPR@5%FPR    FPR@90%TPR    Full model (%)")
    for seed in seeds:
        data = defaultdict(list)
        for row in read_csv("scores/seed_%d.csv" % seed):
            data[row["category"]].append(row)
        check(set(data) == set(cats) and sum(map(len, data.values())) == 2162, str(seed))
        values = defaultdict(list)
        for cat in cats:
            record, rows = runs[seed, cat], data[cat]
            key = "%d/%s" % (seed, cat)
            check(record["code"] == cfg["frozen_code_config_sha256"], key + " hash")
            check(record["backbone"] == "wide_resnet50_2" and record["rep"] == "v2", key)
            for field, param in [("dim", "view_dim"), ("k", "k_nn"), ("agg", "pooling"),
                                 ("cmode", "conflict_mode"), ("lam", "lambda")]:
                check(record[field] == str(params[param]), key + " " + param)
            check(len(rows) == int(record["n_test"]), key + " size")
            labels = [int(r["label"]) for r in rows]
            check(set(labels) == {0, 1} and labels == test_labels.setdefault(cat, labels), key)
            for j, r in enumerate(rows, 1):
                check(int(r["row"]) == j, key + " index")
                a, b = float(r["sel_app"]), float(r["sel_str"])
                e = -math.expm1(-abs(a - b)) * (softplus(a) + softplus(b))
                base = params["alpha"] * a + (1 - params["alpha"]) * b
                risk = base + params["lambda"] * e
                # Each column was independently saved as float32. Account for rounding
                # in the two inputs, including close scores of large magnitude.
                scale = 1 + abs(a) + abs(b)
                tol = 3e-7 * scale * scale
                check(float(r["e_img_sel"]) >= 0 and abs(e - float(r["e_img_sel"])) <= tol, key + " energy")
                check(abs(base - float(r["sel_nocf"])) <= 3e-7 * scale, key + " mean")
                check(abs(risk - float(r["sel_full"])) <= tol, key + " risk")
            for col, method in METHODS.items():
                got = rank_metrics(labels, [float(r[col]) for r in rows])
                saved = ref[seed, cat, col]
                check(int(saved["n_test"]) == len(rows) and int(saved["n_pos"]) == sum(labels), key)
                for m, x in zip(METRICS, got):
                    check(abs(x - float(saved[m])) < 1e-10, "%s %s %s" % (key, method, m))
                values[method].append(got)
        macro = {name: [100 * stats.mean(col) for col in zip(*v)] for name, v in values.items()}
        full = macro["CORIT-AD Full"]
        for view in ("Appearance Only", "Structure Only"):
            diff = [x - y for x, y in zip(full, macro[view])]
            check(all(d > 0 for d in diff[:3]) and diff[3] < 0, "%d %s" % (seed, view))
            macro["Full minus " + view] = diff
        for name, results in macro.items():
            for h, x in zip(HEADERS, results):
                check(abs(x - float(by_seed[seed, name][h])) < 5.1e-10, "%d %s %s" % (seed, name, h))
            across[name].append(results)
        print("%4d  %6.2f   %6.2f       %6.2f        %6.2f" % (seed, *full))
    print("\nMethod                         AUROC          AP       TPR@5%FPR    FPR@90%TPR")
    summary = read_csv("summary.csv")
    check([r["method"] for r in summary] == list(METHODS.values()), "Summary coverage")
    for row in summary:
        name = row["method"]
        cells = []
        for metric, column in zip(METRICS, zip(*across[name])):
            mean, sd = stats.mean(column), stats.stdev(column)
            for suffix, value in (("mean", mean), ("sd", sd)):
                check("%.2f" % value == row[metric + "_" + suffix], name + " " + metric + " " + suffix)
            cells.append("%5.2f +/- %.2f" % (mean, sd))
        print("%-26s %s" % (name, "  ".join(cells)))
    print("\nVerified 60 runs, 10,810 test score rows, 360 category records and 40 seed summaries.")


if __name__ == "__main__":
    main()
