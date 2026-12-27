"""Reject implausible values and convert boxes to pixels."""
import re

SYMBOLS = {"£": "GBP", "€": "EUR", "zł": "PLN", "₩": "KRW", "원": "KRW"}
SIGN = r"(?:€|£|₩|zł|zl|원|eur|gbp|pln|krw|won)"  # currency marks written next to a price
WHOLE = r"(\d{1,3}(?:[.,\s]\d{3})+|\d{1,7})"     # 129, 2100, 30,000, 1 299


def whole_number(text: str) -> float:
    return float(re.sub(r"[.,\s]", "", text))


def to_price(value, currency=None):
    """Price text -> number, or None if it does not look like a price.

    '5,95 €' -> 5.95   '£1.25' -> 1.25   '85p' -> 0.85
    '129 zł' -> 129    '₩30,000' / '30,000원' -> 30000   (whole numbers need a currency mark)
    '30,000' / '2.100' -> 30000 / 2100 only when currency is KRW (thousands separator)
    Bare numbers such as '72' or '144405' are rejected: tags carry article numbers and sizes.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if re.search(r"/|\bper\b|\bfor\b", text):
        return None
    decimal = re.fullmatch(rf"\D{{0,3}}?(\d{{1,3}})[.,](\d{{2}})\s*{SIGN}?", text)
    if decimal:
        return float(f"{decimal[1]}.{decimal[2]}")
    pence = re.fullmatch(r"(\d{1,2})p", text)
    if pence:
        return int(pence[1]) / 100
    # A: a whole number of any size, with a currency mark before or after it
    marked = re.fullmatch(rf"(?:[£€₩]|krw)\s*{WHOLE}(?:\s*{SIGN})?|{WHOLE}\s*,?-?\s*{SIGN}", text)
    if marked:
        return whole_number(marked[1] or marked[2])
    # B: Korean won are whole, grouped in thousands: '30,000' or '2.100'
    if str(currency).upper() == "KRW":
        grouped = re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})+)", text)
        if grouped:
            return whole_number(grouped[1])
    return None


def to_box(box, width, height):
    try:
        x1, y1, x2, y2 = (min(max(float(v), 0), 1000) for v in box)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1 * width / 1000), round(y1 * height / 1000),
            round(x2 * width / 1000), round(y2 * height / 1000)]

def is_unit_price(price, value, text):
    """True if value looks like the per kg, litre or 100 g/ml price, not an old price."""
    number = f"{value:.2f}".replace(".", "[.,]")
    label = r"(?:\b(?:1\s*(?:kg|l)|100\s*(?:g|ml))\b|/\s*(?:kg|l)\b|\bper\s+(?:kg|lit\w+))"
    if re.search(rf"{label}\s*[:=.]?\s*{number}(?!\d)", text, re.I):
        return True
    for amount, unit in re.findall(r"(\d+(?:[.,]\d+)?)\s*(kg|g|ml|cl|l)\b", text, re.I):
        unit = unit.lower()
        grams = float(amount.replace(",", ".")) * {"kg": 1000, "l": 1000, "cl": 10}.get(unit, 1)
        if grams and any(abs(value - price * base / grams) <= 0.011 for base in (100, 1000)):
            return True
    return False


def confidence(price, product_box, tag_box):
    """Never 'high': there is no independent check of the model's reading."""
    if price is None or not product_box or not tag_box:
        return "low"
    centre_y = (tag_box[1] + tag_box[3]) / 2
    gap = max(product_box[0], tag_box[0]) - min(product_box[2], tag_box[2])
    near = gap < 0.5 * (product_box[2] - product_box[0])  # negative gap means they overlap
    return "medium" if near and centre_y > (product_box[1] + product_box[3]) / 2 else "low"

def in_ocr(price, text):
    whole, cents = divmod(round(price * 100), 100)
    # OCR often reads a trailing € as 6 or 8
    pattern = rf"(?<!\d){whole}\s*[.,]?\s*{cents:02d}[68]?(?!\d)"
    if cents == 0:
        pattern += rf"|(?<![\d.,]){whole}(?![\d.,])"
    return re.search(pattern, text) is not None


def clean(item, width, height):
    product_box = to_box(item.get("product_box"), width, height)
    tag_box = to_box(item.get("tag_box"), width, height)
    raw = item.get("price")
    hint = item.get("currency")
    price = to_price(raw, hint) if tag_box else None  # no tag, no price
    was = to_price(item.get("was_price"), hint) if price is not None else None
    if was is not None and was <= price:
        was = None
    text = f"{item.get('description') or ''} | {item.get('ocr_text') or ''}"
    if was is not None and is_unit_price(price, was, text):
        was = None
    currency = next((code for sign, code in SYMBOLS.items() if sign in str(raw).lower()),
                    item.get("currency"))
    description = item.get("description")
    if to_price(description) is not None:
        description = None
    return {
        "brand": item.get("brand") or "Not detected",
        "description": description,
        "price": "Not detected" if price is None else price,
        "price_text": raw,  # E: as the model read it, to see why a price was rejected
        "was_price": was,
        "currency": currency if price is not None else None,
        "promo": price is not None and (was is not None or bool(item.get("multi_buy"))),
        "confidence": (confidence(price, product_box, tag_box)
                       if price is not None and in_ocr(price, item.get("ocr_text", "")) else "low"),
        "product_box": product_box,
        "tag_box": tag_box,
    }