"""Run the pipeline on every test photo and save the predictions, for comparing settings.

Usage: python -m scripts.run_all RUN_NAME [--limit N] [--images] [--only photo1.jpg ...]
Settings come from the environment (LITE_MODEL, PRODUCT_IMGSZ, PRODUCT_CONF, LITE_SIMILAR).
Writes runs/RUN_NAME/predictions.jsonl, one line per photo. Photos already in it are
skipped, so an interrupted run continues where it stopped.
"""
import json
import os
import sys
import time
from pathlib import Path

PHOTOS = Path("Test_Photos")
SUPPORTED = {".jpg", ".jpeg", ".png", ".heic"}
SETTINGS = ("LITE_MODEL", "PRODUCT_IMGSZ", "PRODUCT_CONF", "LITE_SIMILAR", "LITE_BATCH")


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    name, images = args[0], "--images" in args
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    only = set(args[args.index("--only") + 1:]) - {"--images"} if "--only" in args else None
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)

    from src.lite import pick_lite_model
    from src.pipeline import load_models, process
    settings = {key: os.getenv(key) for key in SETTINGS}
    settings["LITE_MODEL"] = pick_lite_model()
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    done_file = out / "predictions.jsonl"
    done = set()
    if done_file.exists():
        done = {json.loads(line)["photo"] for line in done_file.read_text(encoding="utf-8").splitlines()}
    photos = sorted(p for p in PHOTOS.rglob("*") if p.suffix.lower() in SUPPORTED
                    and (only is None or p.name in only))
    todo = [p for p in photos if p.name not in done]
    print(f"{name}: {len(photos)} photos, {len(done)} already done, {len(todo)} to run", flush=True)
    if limit:  # run a chunk and exit, so a fresh process frees all memory (see scripts.sweep)
        todo = todo[:limit]
    if not todo:
        return

    load_models()
    start = time.perf_counter()
    with done_file.open("a", encoding="utf-8") as file:
        for number, path in enumerate(todo, 1):
            result = process(path.name, path.read_bytes())
            if images and result["image"] is not None:
                result["image"].save(out / f"{path.stem}.jpg", quality=85)
            record = {"photo": path.name, "folder": path.parent.name, "seconds": result["seconds"],
                      "error": result["error"], "rows": result["rows"]}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            elapsed = time.perf_counter() - start
            print(f"[{number}/{len(todo)}] {path.name}: {len(result['rows'])} tags, "
                  f"{result['seconds']:.1f}s (eta {elapsed / number * (len(todo) - number) / 60:.0f} min)",
                  flush=True)


if __name__ == "__main__":
    main()
