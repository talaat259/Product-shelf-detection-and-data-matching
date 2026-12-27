"""YOLO detectors: price tags (Open Food Facts, AGPL-3.0) and products (SKU-110K, research terms)."""
import os
from functools import lru_cache

from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO

TAG_REPO, TAG_WEIGHTS = "openfoodfacts/price-tag-detection", "weights/model.onnx"
PRODUCT_REPO = "chistopat/sku110k-yolo11-object-detector"
# YOLO11s .pt (checksum-verified against the repo's checksums.sha256). The .pt accepts any input
# size; the .onnx export is fixed at 640. SKU-110K photos show whole aisles of small products,
# so on close-up shelf photos a SMALLER size than 640 finds more: 416 did best in our tests.
PRODUCT_WEIGHTS = os.getenv("PRODUCT_WEIGHTS", "weights/sku110k-yolo11-s640.pt")
PRODUCT_IMGSZ = int(os.getenv("PRODUCT_IMGSZ", "416"))
PRODUCT_CONF = float(os.getenv("PRODUCT_CONF", "0.25"))


@lru_cache(maxsize=1)
def load_detector() -> YOLO:
    return YOLO(hf_hub_download(TAG_REPO, TAG_WEIGHTS), task="detect")


@lru_cache(maxsize=1)
def load_product_detector() -> YOLO:
    return YOLO(hf_hub_download(PRODUCT_REPO, PRODUCT_WEIGHTS), task="detect")


def run(model: YOLO, image: Image.Image, imgsz: int, conf: float) -> list[dict]:
    """Pixel [x1, y1, x2, y2] boxes, top to bottom then left to right."""
    result = model.predict(image, imgsz=imgsz, conf=conf, max_det=500, verbose=False)[0]
    found = [{"box": [round(v) for v in box], "score": round(score, 3)}
             for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
    return sorted(found, key=lambda d: (d["box"][1], d["box"][0]))


def detect_tags(image: Image.Image, conf: float = 0.25) -> list[dict]:
    return run(load_detector(), image, 960, conf)


def detect_products(image: Image.Image) -> list[dict]:
    size = 640 if PRODUCT_WEIGHTS.endswith(".onnx") else PRODUCT_IMGSZ  # ONNX is fixed at 640
    return run(load_product_detector(), image, size, PRODUCT_CONF)


def crop_tag(image: Image.Image, box: list[int], pad: float = 0.08) -> Image.Image:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    crop = image.crop((max(0, round(x1 - dx)), max(0, round(y1 - dy)),
                       min(image.width, round(x2 + dx)), min(image.height, round(y2 + dy))))
    if crop.width < 448:  # enlarge small tags so digits are easier to read
        scale = 448 / crop.width
        crop = crop.resize((448, max(1, round(crop.height * scale))), Image.LANCZOS)
    return crop
