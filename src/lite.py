"""Lite mode: YOLO finds tags and products, a small VLM reads each tag and picks its product;
identical neighbours on the same shelf are then added by size and colour."""
import difflib
import json
import os
import re
import statistics
import time
import unicodedata
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .detector import crop_tag, detect_products, detect_tags

TAG_SIDE = 512       # long side of the tag crop
CONTEXT_SIDE = 768   # long side of the marked crop with the nearby products
MAX_CANDIDATES = 8
BATCH = int(os.getenv("LITE_BATCH", "8"))

SIMILAR = float(os.getenv("LITE_SIMILAR", "0.55"))  # colour match needed to add a neighbour

TAG_PROMPT = """Image 1 is cut from a shelf photo where a detector found a price tag. Image 2 shows it
in a red box, with the nearby products in blue boxes numbered 1 to {count}.
Copy text exactly as printed, keeping accents; never translate.
Return only one JSON object with these keys:
"is_price_tag": true if image 1 is a shelf-edge price tag showing a price; false for a notice,
warning label, poster or packaging
"description": product name printed on the tag, or null
"price": what one item costs now, copied exactly as printed WITH its currency sign
(examples "5,95 €", "£1.25", "129 zł", "₩30,000"), or null
"was_price": crossed-out or "was" price, copied the same way, or null
"currency": "GBP", "EUR", "PLN", "KRW" or null
"multi_buy": offer text such as "2 for £3", or null
"product": the number of the ONE blue box that best shows the product this tag describes, or null
"brand": brand printed on that product's packaging, or null
Choose by what the tag describes, not only by position. Never use a unit price
(per kg or litre) as price or was_price. Never guess: use null."""


PRODUCT_PROMPT = """This is one product from a store shelf. Read its packaging.
Copy text exactly as printed, keeping accents; never translate.
Return only one JSON object with these keys:
"brand": brand printed on the packaging, or null
"name": product name printed on the packaging, or null
"variant": flavour, scent, SPF or type printed (example "SPF 30", "Mango"), or null
"size": size or volume printed (example "200 ml"), or null
Never guess: use null for anything you cannot read."""
VERIFY_ALTERNATIVES = 2  # other candidates read when the first pick does not match


def parse_items(reply: str) -> list[dict]:
    """Every complete JSON object in a model reply, so a cut-off reply still gives results."""
    decoder, items, position = json.JSONDecoder(), [], reply.find("{")
    while position != -1:
        try:
            item, end = decoder.raw_decode(reply, position)
            items.append(item)
        except json.JSONDecodeError:
            end = position + 1
        position = reply.find("{", end)
    return items


def pick_lite_model() -> str:
    return os.getenv("LITE_MODEL", "Qwen/Qwen3-VL-2B-Instruct")  # or Qwen/Qwen3.5-0.8B: faster, less accurate


@lru_cache(maxsize=1)
def load_lite():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found. Check the NVIDIA driver and install CUDA PyTorch.")
    model_id = pick_lite_model()
    print("Loading", model_id, "on", torch.cuda.get_device_name(0), flush=True)
    # bf16, no quantization: the model is small, and bitsandbytes would only slow it down
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"  # needed to batch generation
    blank = Image.new("RGB", (64, 64))
    detect_tags(blank), detect_products(blank)  # loads both detectors too
    return processor, model.eval()


def overlap(a, b) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def shelf_window(tag, tags, image_width):
    """x range from the previous to the next tag on the same shelf (tags overlapping in y)."""
    x1, y1, x2, y2 = tag
    centre = (x1 + x2) / 2
    same = [(t[0] + t[2]) / 2 for t in tags if t is not tag and min(t[3], y2) - max(t[1], y1) > 0]
    left = max((c for c in same if c < centre), default=x1 - 1.5 * (x2 - x1))
    right = min((c for c in same if c > centre), default=x2 + 1.5 * (x2 - x1))
    return max(0, left), min(image_width, right)


def candidates(tag, window, products, product_height):
    """Up to MAX_CANDIDATES products centred between the neighbouring tags,
    on the shelf above the tag, else just below it."""
    x1, y1, x2, y2 = tag
    height = y2 - y1
    centre = (x1 + x2) / 2

    def near(box):
        return window[0] <= (box[0] + box[2]) / 2 <= window[1]

    above = [p for p in products if near(p) and y1 - 1.5 * product_height <= p[3] <= y2 + 0.5 * height]
    below = [p for p in products if near(p) and y1 - 0.5 * height <= p[1] <= y2 + 1.5 * product_height]
    chosen = above or below
    chosen.sort(key=lambda p: abs((p[0] + p[2]) / 2 - centre))
    return sorted(chosen[:MAX_CANDIDATES], key=lambda p: p[0])  # numbered left to right


def context_image(image, tag, boxes):
    """Crop around the tag and its candidates, tag in red, candidates numbered in blue."""
    xs = [tag[0], tag[2]] + [v for b in boxes for v in (b[0], b[2])]
    ys = [tag[1], tag[3]] + [v for b in boxes for v in (b[1], b[3])]
    pad = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys))
    left, top = max(0, round(min(xs) - pad)), max(0, round(min(ys) - pad))
    crop = image.crop((left, top, min(image.width, round(max(xs) + pad)),
                       min(image.height, round(max(ys) + pad))))
    draw = ImageDraw.Draw(crop)
    line = max(2, max(crop.size) // 200)
    font = max(14, max(crop.size) // 18)

    def shift(b):
        return [b[0] - left, b[1] - top, b[2] - left, b[3] - top]

    draw.rectangle(shift(tag), outline="red", width=line)
    for number, box in enumerate(boxes, 1):
        box = shift(box)
        draw.rectangle(box, outline="blue", width=line)
        draw.text((box[0] + line, box[1] + line), str(number), fill="blue", font_size=font,
                  stroke_width=max(1, font // 8), stroke_fill="white")
    crop.thumbnail((CONTEXT_SIDE, CONTEXT_SIDE))
    return crop


@torch.inference_mode()
def ask_batch(requests: list[tuple[list, str]], max_tokens: int) -> list[str]:
    """requests: (images, prompt) per question. Answers come back in the same order."""
    processor, model = load_lite()
    replies = []
    for start in range(0, len(requests), BATCH):
        conversations = [[{"role": "user", "content": [
            *({"type": "image", "image": im} for im in images),
            {"type": "text", "text": prompt},
        ]}] for images, prompt in requests[start:start + BATCH]]
        inputs = processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", padding=True, enable_thinking=False,
        ).to(model.device)
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        replies += processor.batch_decode(output[:, inputs["input_ids"].shape[-1]:],
                                          skip_special_tokens=True)
    return replies


def first_object(reply: str) -> dict:
    found = parse_items(reply)
    return found[0] if found else {}


def words(text) -> list[str]:
    plain = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain.lower())


SPF = r"spf\s*(\d+)\b(?!\s*(?:ml|l|g|kg|cl)\b)|\b(\d+)\s*spf"
SIZE = r"(\d+)\s*(?:ml|l|g|kg|cl)\b"


def numbers(text, pattern) -> set[str]:
    """Numbers a pattern captures; with two groups, whichever one matched."""
    found = re.findall(pattern, " ".join(words(text)))
    return {"".join(m) if isinstance(m, tuple) else m for m in found}


# Words too common on packs and tags to show two products are the same.
COMMON = set("""the and with for from per pack sauce flavour flavor original new classic extra
mit und der die das fur von avec pour les des con por sin para del los las con een van met voor
z na do bez dla oraz ml cl kg spf protect protection gratis free promo offer deal korting
actie price prijs precio prix preis cena""".split())


def match_score(tag_text, reading):
    """How well a product's packaging agrees with a tag, or None if there is too little text.

    Many tags never print the brand, or abbreviate it, so a brand missing from the tag
    is not by itself a mismatch:
      brand on the tag +1;  product name/variant words on the tag +1;
      neither brand nor any name word on the tag -1 (probably a different product);
      SPF agrees +1 / conflicts -2;  size agrees +1 / conflicts -0.5 (pack print is often misread).
    """
    tag = words(tag_text)
    brand = [w for w in words(reading.get("brand")) if len(w) >= 3]
    name = [w for w in words(" ".join(str(reading.get(k) or "") for k in ("name", "variant")))
            if len(w) >= 4 and not w.isdigit() and w not in COMMON]
    if not tag or not (brand or name):
        return None
    if not any(len(w) >= 4 and w.isalpha() and w not in COMMON for w in tag):
        return None  # the tag text is only numbers or promo words ("2 for 1", "449"), not a name
    # also try adjacent tag words joined, for brands split on tags ("FUEL FIL" = FULFIL)
    tag_terms = tag + [x + y for x, y in zip(tag, tag[1:])]

    def found(word):
        return any(difflib.SequenceMatcher(None, word, t).ratio() >= 0.8 for t in tag_terms)
    brand_hit = bool(brand) and sum(map(found, brand)) / len(brand) >= 0.5
    name_hit = any(map(found, name))
    score = brand_hit + name_hit if (brand_hit or name_hit) else -1
    product_text = " ".join(str(reading.get(k) or "") for k in ("name", "variant", "size"))
    for pattern, agree, conflict in ((SPF, 1, -2), (SIZE, 1, -0.5)):
        on_tag, on_pack = numbers(tag_text, pattern), numbers(product_text, pattern)
        if on_tag and on_pack:
            score += agree if on_tag & on_pack else conflict
    return score


def compare(tag_text, reading):
    """True: clearly the tag's product. False: clearly not. None: unsure."""
    score = match_score(tag_text, reading)
    if score is None:
        return None
    return True if score >= 1 else False if score < 0 else None


def verify(image, jobs):
    """jobs: (key, product box, tag item). Reads each product crop; returns {key: reading}."""
    if not jobs:
        return {}
    requests = []
    for _, box, item in jobs:
        crop = crop_tag(image, box, pad=0.03)
        crop.thumbnail((TAG_SIDE, TAG_SIDE))
        requests.append(([crop], PRODUCT_PROMPT))  # blind: never shown the tag text
    replies = ask_batch(requests, 100)
    readings = {}
    for (key, _, item), reply in zip(jobs, replies):
        reading = first_object(reply)
        reading["score"] = match_score(item.get("description"), reading)
        reading["matches_tag"] = compare(item.get("description"), reading)
        readings[key] = reading
    return readings


def picked(item, count):
    """The 1-based product number from the reply, or None."""
    value = item.get("product")
    if value is None and isinstance(item.get("products"), list) and item["products"]:
        value = item["products"][0]  # tolerate the plural form
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if 1 <= number <= count else None


def signature(image, box):
    """Normalised colour histogram of a box, for comparing products."""
    crop = image.crop(box).convert("RGB").resize((24, 48))
    pixels = np.asarray(crop).reshape(-1, 3) // 43  # 6 levels per channel
    hist = np.bincount(pixels[:, 0] * 36 + pixels[:, 1] * 6 + pixels[:, 2], minlength=216)
    return hist / hist.sum()


def similar(image, a, b) -> float:
    return float(np.minimum(signature(image, a), signature(image, b)).sum())


def expand(image, boxes, chosen):
    """Indexes of the chosen box plus identical-looking neighbours side by side on its shelf."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    base = boxes[chosen]
    width, height = base[2] - base[0], base[3] - base[1]
    group = [chosen]
    for step in (-1, 1):  # walk left, then right
        current = chosen
        position = order.index(chosen) + step
        while 0 <= position < len(order):
            i = order[position]
            box, last = boxes[i], boxes[current]
            same_row = min(box[3], base[3]) - max(box[1], base[1]) >= 0.5 * min(height, box[3] - box[1])
            close = max(box[0], last[0]) - min(box[2], last[2]) <= 0.5 * width
            sized = 0.7 <= (box[3] - box[1]) / height <= 1.4
            if not (same_row and close and sized and similar(image, box, base) >= SIMILAR):
                break
            group.append(i)
            current, position = i, position + step
    return group


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def analyse_lite(image: Image.Image) -> list[dict]:
    t = time.perf_counter()
    tags = detect_tags(image)
    products = [p["box"] for p in detect_products(image)]
    print(f"detectors: {time.perf_counter() - t:.1f}s, {len(tags)} tags, "
          f"{len(products)} products", flush=True)
    product_height = (statistics.median(p[3] - p[1] for p in products) if products
                      else image.height / 6)
    requests, options = [], []
    tag_boxes = [t["box"] for t in tags]
    for tag in tags:
        window = shelf_window(tag["box"], tag_boxes, image.width)
        boxes = candidates(tag["box"], window, products, product_height)
        tag_crop = crop_tag(image, tag["box"])
        tag_crop.thumbnail((TAG_SIDE, TAG_SIDE))
        requests.append((tag_crop, context_image(image, tag["box"], boxes), len(boxes)))
        options.append(boxes)
    t = time.perf_counter()
    replies = ask_batch([([tag_crop, context], TAG_PROMPT.format(count=max(count, 1)))
                         for tag_crop, context, count in requests], 160)
    print(f"lite vlm tags: {time.perf_counter() - t:.1f}s", flush=True)

    def scale(box):  # pixels -> the 0-1000 scale clean() expects
        return [box[0] * 1000 / image.width, box[1] * 1000 / image.height,
                box[2] * 1000 / image.width, box[3] * 1000 / image.height]

    kept, dropped = [], 0  # (tag, candidate boxes, item, chosen 0-based index or None)
    for tag, boxes, reply in zip(tags, options, replies):
        item = first_object(reply)
        if item.get("is_price_tag") is False:  # notices and warning labels the detector caught
            dropped += 1
            continue
        chosen = picked(item, len(boxes))
        item["matched_by"] = "vlm" if chosen else None
        if not chosen and boxes:  # fall back to the product most in line with the tag
            best = max(range(len(boxes)), key=lambda i: overlap(boxes[i], tag["box"]))
            if overlap(boxes[best], tag["box"]) > 0:
                chosen, item["matched_by"] = best + 1, "geometry"
        kept.append([tag, boxes, item, chosen - 1 if chosen else None])
    if dropped:
        print(f"dropped {dropped} detection(s) that are not price tags", flush=True)

    # Read each chosen product like a tag and check it is what the tag describes.
    t = time.perf_counter()
    readings = verify(image, [(n, boxes[c], item) for n, (_, boxes, item, c) in enumerate(kept)
                              if c is not None])
    retry = []
    for n, (tag, boxes, item, c) in enumerate(kept):
        if c is not None and readings[n].get("matches_tag") is False:
            centre = (tag["box"][0] + tag["box"][2]) / 2
            others = sorted((i for i in range(len(boxes)) if i != c),
                            key=lambda i: abs((boxes[i][0] + boxes[i][2]) / 2 - centre))
            retry += [((n, i), boxes[i], item) for i in others[:VERIFY_ALTERNATIVES]]
    second = verify(image, retry)
    switched = 0
    for (n, i), reading in second.items():
        tag, boxes, item, c = kept[n]
        best = readings[n].get("score")
        if (reading.get("matches_tag") is True and readings[n].get("matches_tag") is False
                and (best is None or reading["score"] > best)):
            kept[n][3], readings[n] = i, reading  # first matching alternative wins
            item["matched_by"] = "vlm-verified-switch"
            switched += 1
    print(f"lite vlm products: {time.perf_counter() - t:.1f}s, {len(readings)} read, "
          f"{len(retry)} alternatives, {switched} switched", flush=True)

    items = []
    for n, (tag, boxes, item, c) in enumerate(kept):
        reading = readings.get(n, {})
        item["verified"] = reading.get("matches_tag") if c is not None else None
        item["tag_brand"] = item.get("brand")
        if reading.get("brand"):  # the sharp product crop reads the brand better
            item["brand"] = reading["brand"]
        item["product_name"] = " ".join(str(reading[k]) for k in ("name", "variant", "size")
                                        if reading.get(k)) or None
        group = expand(image, boxes, c) if c is not None else []
        item["product_box"] = scale(union([boxes[i] for i in group])) if group else None
        item["facings"] = len(group)
        item["tag_box"] = scale(tag["box"])
        item["detector_score"] = tag["score"]
        items.append(item)
    return items
