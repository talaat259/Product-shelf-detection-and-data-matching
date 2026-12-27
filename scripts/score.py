"""Compare runs: accuracy on labelled photos, proxy scores on all photos.

Usage: python -m scripts.score [runs/NAME ...]   (default: every folder in runs/)
Labels: labels/labels.csv (see labels/README.md). A photo counts as labelled when every
one of its rows has a status.
"""
import csv
import difflib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


def words(text):
    plain = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain.lower())


def same_brand(a, b) -> bool:
    a, b = " ".join(words(a)), " ".join(words(b))
    if not a or not b:
        return False
    return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def number(value):
    try:
        return round(float(str(value).replace(",", ".")), 2)
    except (TypeError, ValueError):
        return None


def load_labels(path=Path("labels/labels.csv")):
    if not path.exists():
        return {}
    by_photo = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            by_photo[row["photo"]].append(row)
    return {photo: [{"price": number(r["price"]), "was_price": number(r["was_price"]),
                     "brand": r["brand"].strip()} for r in rows if number(r["price"]) is not None]
            for photo, rows in by_photo.items() if all(r["status"].strip() for r in rows)}


def pair(truth, predicted):
    """Greedy pairs of (truth, prediction) with the same price, brand agreement first."""
    free, pairs = list(predicted), []
    for t in truth:
        same = [p for p in free if p["price"] == t["price"]]
        if same:
            best = max(same, key=lambda p: same_brand(t["brand"], p["brand"]))
            free.remove(best)
            pairs.append((t, best))
    return pairs


def score_run(folder: Path, labels):
    records = [json.loads(l) for l in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for rec in records for r in rec["rows"]]
    priced = [r for r in rows if isinstance(r["price"], float)]
    verified = defaultdict(int)
    for r in rows:
        verified[str(r.get("verified"))] += 1
    proxy = {
        "photos": len(records),
        "errors": sum(1 for rec in records if rec["error"]),
        "tags/photo": len(rows) / max(1, len(records)),
        "price read %": 100 * len(priced) / max(1, len(rows)),
        "verified %": 100 * verified["True"] / max(1, len(rows)),
        "mismatch %": 100 * verified["False"] / max(1, len(rows)),
        "s/photo": sum(rec["seconds"] for rec in records) / max(1, len(records)),
    }
    truth_n = pred_n = paired_n = brand_ok = brand_n = was_ok = 0
    vt_total = vt_right = 0
    scored = 0
    for rec in records:
        truth = labels.get(rec["photo"])
        if truth is None:
            continue
        scored += 1
        predicted = [{"price": round(r["price"], 2), "was_price": number(r["was_price"]),
                      "brand": "" if r["brand"] == "Not detected" else r["brand"],
                      "verified": r.get("verified")}
                     for r in rec["rows"] if isinstance(r["price"], float)]
        pairs = pair(truth, predicted)
        truth_n, pred_n, paired_n = truth_n + len(truth), pred_n + len(predicted), paired_n + len(pairs)
        for t, p in pairs:
            if t["brand"]:
                brand_n += 1
                brand_ok += same_brand(t["brand"], p["brand"])
            was_ok += t["was_price"] == p["was_price"]
        right = {id(p) for t, p in pairs if not t["brand"] or same_brand(t["brand"], p["brand"])}
        for p in predicted:
            if p["verified"] is True:
                vt_total += 1
                vt_right += id(p) in right
    recall = paired_n / truth_n if truth_n else None
    precision = paired_n / pred_n if pred_n else None
    accuracy = {
        "labelled photos": scored,
        "price recall %": recall and 100 * recall,
        "price precision %": precision and 100 * precision,
        "price F1 %": (recall and precision) and 200 * recall * precision / (recall + precision),
        "brand right %": brand_n and 100 * brand_ok / brand_n,
        "was_price right %": paired_n and 100 * was_ok / paired_n,
        "verified rows right %": vt_total and 100 * vt_right / vt_total,
    } if scored else {"labelled photos": 0}
    return proxy, accuracy


def table(title, results):
    keys = list(next(iter(results.values())))
    width = max(len(k) for k in keys)
    print(f"\n{title}")
    print(" " * width, *(name[:18].rjust(18) for name in results))
    for key in keys:
        cells = []
        for values in results.values():
            v = values.get(key)
            cells.append("-".rjust(18) if v is None else f"{v:18.1f}" if isinstance(v, float) else str(v).rjust(18))
        print(key.ljust(width), *cells)


def main():
    folders = [Path(a) for a in sys.argv[1:]] or sorted(p for p in Path("runs").iterdir()
                                                        if (p / "predictions.jsonl").exists())
    labels = load_labels()
    print(f"labels: {len(labels)} fully labelled photo(s)")
    proxy, accuracy = {}, {}
    for folder in folders:
        proxy[folder.name], accuracy[folder.name] = score_run(folder, labels)
    table("ACCURACY on labelled photos (the deciding numbers)", accuracy)
    table("PROXY on every photo in the run", proxy)


if __name__ == "__main__":
    main()
