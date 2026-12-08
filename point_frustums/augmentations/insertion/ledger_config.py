"""
Derive the classes block of InsertSyntheticObjects from an object ledger (expmgr Duel, `<run>/ledgers/*.db`): insert
where the model misses objects and where the data has few of them.

Per class, the operating threshold is the one with the best F1 on the ledger. Per class and distance bin:
    need = (1 - recall) * min(max_rarity, sqrt(reference count / (count + 1)))
with the reference count the median count over all class/bin cells, and the recall of a bin shrunk towards the class's
overall recall (as if `--prior` more objects at that recall were in the bin; a bin with 1 object says little). A class's weights are its needs (with a floor of
`--floor` x its largest need, so no bin is left out entirely), its rate is proportional to its total need, scaled so
the rates add up to `--total-rate` and capped at `--max-rate`.

python -m point_frustums.augmentations.insertion.ledger_config --ledger <run>/ledgers/<file>.db \
    --classes bicycle motorcycle trailer construction_vehicle
"""

import argparse
import json
import sqlite3

import numpy as np


def best_f1_thresholds(obj_cls, obj_score, det_cls, det_score, det_obj, n_classes) -> np.ndarray:
    thresholds = np.full(n_classes, 0.5)
    for c in range(n_classes):
        found = np.sort(obj_score[(obj_cls == c) & (obj_score > 0)])[::-1]
        n_obj = int((obj_cls == c).sum())
        if n_obj == 0 or len(found) == 0:
            continue
        fp_scores = np.sort(det_score[(det_cls == c) & (det_obj < 0)])
        tp = np.arange(1, len(found) + 1)
        fp = len(fp_scores) - np.searchsorted(fp_scores, found, side="left")
        f1 = 2 * tp / (2 * tp + fp + (n_obj - tp))
        thresholds[c] = found[int(np.argmax(f1))]
    return thresholds


def ledger_classes(path: str) -> list[str]:
    """The class names of a ledger, in the order of its labels (recorded from the model's dataset config)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    (value,) = con.execute("SELECT value FROM meta WHERE key = 'classes'").fetchone()
    con.close()
    return json.loads(value)


def recall_table(path: str, bins: np.ndarray, class_names: list[str]):
    """Per class and distance bin: the number of objects and of those found at the class's best-F1 threshold."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    obj = np.array(con.execute("SELECT cls, x, y, score FROM objects").fetchall(), np.float64)
    det = np.array(con.execute("SELECT cls, score, obj FROM dets").fetchall(), np.float64)
    con.close()
    n_classes = len(class_names)
    obj_cls, obj_score = obj[:, 0].astype(int), obj[:, 3]
    thresholds = best_f1_thresholds(obj_cls, obj_score, det[:, 0].astype(int), det[:, 1], det[:, 2], n_classes)
    distance = np.hypot(obj[:, 1], obj[:, 2])
    b = np.clip(np.searchsorted(bins, distance, side="right") - 1, 0, len(bins) - 2)
    counts = np.zeros((n_classes, len(bins) - 1))
    found = np.zeros_like(counts)
    np.add.at(counts, (obj_cls, b), 1)
    np.add.at(found, (obj_cls, b), obj_score >= thresholds[obj_cls])
    return counts, found, thresholds


def derive(counts, found, classes: list[int], total_rate, max_rate, floor, prior: float = 5.0, max_rarity: float = 3.0):  # pylint: disable=too-many-arguments
    overall = found.sum(1, keepdims=True) / np.maximum(counts.sum(1, keepdims=True), 1)
    recall = (found + prior * overall) / (counts + prior)
    reference = np.median(counts[counts > 0])
    need = (1 - recall) * np.minimum(max_rarity, np.sqrt(reference / (counts + 1)))
    out = {}
    totals = {c: need[c].sum() for c in classes}
    scale = total_rate / max(sum(totals.values()), 1e-9)
    for c in classes:
        weights = np.maximum(need[c], floor * need[c].max())
        weights = weights / weights.sum()
        out[c] = {"rate": round(min(max_rate, totals[c] * scale), 2), "weights": [round(float(w), 3) for w in weights]}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--classes", nargs="+", default=["bicycle", "motorcycle", "trailer", "construction_vehicle"])
    parser.add_argument("--bins", nargs="+", type=float, default=[0, 10, 20, 30, 40, 50, 60])
    parser.add_argument("--total-rate", type=float, default=4.0, help="Expected inserted objects per sample")
    parser.add_argument("--max-rate", type=float, default=2.0)
    parser.add_argument("--floor", type=float, default=0.1)
    parser.add_argument("--prior", type=float, default=5.0)
    parser.add_argument("--max-rarity", type=float, default=3.0)
    args = parser.parse_args(argv)
    bins = np.asarray(args.bins)
    class_names = ledger_classes(args.ledger)
    counts, found, thresholds = recall_table(args.ledger, bins, class_names)
    recall = np.divide(found, counts, out=np.zeros_like(counts), where=counts > 0)
    selected = [class_names.index(c) for c in args.classes]
    block = derive(counts, found, selected, args.total_rate, args.max_rate, args.floor, args.prior, args.max_rarity)
    print(f"# from {args.ledger}")
    print("# class: objects per bin / recall per bin (best-F1 threshold)")
    for c in selected:
        print(
            f"#   {class_names[c]}: {counts[c].astype(int).tolist()} / {np.round(recall[c], 2).tolist()} ({thresholds[c]:.2f})"
        )
    print(f"distance_bins: {[float(x) for x in bins]}")
    print("classes:")
    for c, cfg in block.items():
        print(f"  {class_names[c]}: {{rate: {cfg['rate']}, weights: {cfg['weights']}}}")


if __name__ == "__main__":
    main()
