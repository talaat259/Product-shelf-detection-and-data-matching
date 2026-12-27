"""Run one uploaded file through the models. Errors are returned, never raised."""
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from pillow_heif import register_heif_opener

from .lite import analyse_lite, load_lite
from .validator import clean

register_heif_opener()
SUPPORTED = {".jpg", ".jpeg", ".png", ".heic"}
COLUMNS = ["photo", "product_no", "brand", "description", "product_name", "price", "was_price",
           "currency", "promo", "verified", "confidence", "price_text"]


def load_models():
    load_lite()  # YOLO tag + product detectors and the VLM


def draw_boxes(image, rows):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width = max(3, marked.width // 400)
    for row in rows:
        for key, colour in (("product_box", "blue"), ("tag_box", "red")):
            box = row.get(key)
            if box:
                draw.rectangle(box, outline=colour, width=width)
                draw.text(box[:2], str(row["product_no"]), fill=colour, font_size=width * 8,
                          stroke_width=width // 2, stroke_fill="white")
    marked.thumbnail((1600, 1600))  # keeps a 20-photo batch small in memory
    return marked


def read_photo(name, image):
    rows = []
    for number, item in enumerate(analyse_lite(image), 1):
        row = {"photo": name, "product_no": number, **clean(item, *image.size),
               "product_name": item.get("product_name"), "verified": item.get("verified"),
               "matched_by": item.get("matched_by"), "facings": item.get("facings")}
        # a readable price on a clear tag, and the VLM confirmed
        # from the product's own packaging that it is the product the tag describes
        if (row["price"] != "Not detected" and item["detector_score"] >= 0.5
                and row["product_box"] and item.get("verified") is True):
            row["confidence"] = "medium"
        rows.append(row)
    return rows


def process(name: str, data: bytes) -> dict:
    result = {"photo": name, "rows": [], "image": None, "error": None, "seconds": 0.0}
    start = time.perf_counter()
    try:
        if Path(name).suffix.lower() not in SUPPORTED:
            raise ValueError("Unsupported file type. Use JPG, JPEG, PNG or HEIC.")
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except Exception as error:
            raise ValueError("The image is corrupt or cannot be opened.") from error
        # upright from the EXIF orientation only; there is no rotation check
        result["rows"] = read_photo(name, image)
        result["image"] = draw_boxes(image, result["rows"])
    except Exception as error:  # one bad file must not stop the batch
        result["error"] = str(error)
    result["seconds"] = time.perf_counter() - start
    return result