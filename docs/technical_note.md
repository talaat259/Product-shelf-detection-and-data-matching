# Technical note

## 1. Problem

Given a photo of a store shelf, list every shelf-edge price tag with its current price,
any crossed-out price or multi-buy offer, and the product the tag belongs to. Photos come from
18 store folders from at least 6 countries (UK, Spain, Germany, the Netherlands, Poland, South Korea), 10 photos
each, as JPEG and HEIC from phones: close-ups of one product up to full shelves with 80 tags.

Constraints: run locally on one 8 GB laptop GPU, in reasonable time per photo, with no labelled
training data.

## 2. Architecture

```
photo ─► EXIF upright
          │
          ├─► Tag detector (YOLO11x, 960 px) ───────────┐
          └─► Product detector (YOLO11s, 416 px) ───────┤
                                                        ▼
                 per tag: candidate products on the shelf next to it (geometry)
                                                        ▼
       VLM pass 1, per tag, batched: tag crop + numbered context crop
         -> is it a price tag?  price, was-price, currency, offer, description,
            which numbered product it belongs to
                                                        ▼
       VLM pass 2, per matched product, batched: product crop read blind
         -> brand, name, variant, size  ──►  rule-based comparison with the tag
            (mismatch -> read the 2 nearest alternatives, switch if one agrees better)
                                                        ▼
       add identical neighbours (same row, size, colour)  ──►  clean values  ──►  rows + image
```

### 2.1 Detection (`src/detector.py`)

- **Tags:** Open Food Facts `price-tag-detection`, YOLO11x exported to ONNX, fixed 960 px input,
  confidence 0.25. Runs through ONNX Runtime on CUDA.
- **Products:** SKU-110K YOLO11s (`.pt`, SHA-256 checked against the repo's checksums),
  416 px input, confidence 0.25. It only finds "a product", not which one.

Both detectors get the same full-resolution upright photo; Ultralytics resizes internally and
returns boxes in original pixels. Together they take 0.1 to 0.7 s per photo.

### 2.2 Candidate products (`src/lite.py: shelf_window, candidates`)

A tag's products sit on the shelf directly above it (or below, for tags hanging over the
products). For each tag the code takes the tags on the same shelf (vertical overlap) and keeps
products whose centre lies between the neighbouring tags' centres and whose bottom edge lies
within about one product height of the tag. The 8 nearest are numbered left to right.

### 2.3 Reading the tag (`TAG_PROMPT`)

Qwen3-VL-2B (bf16, about 5.4 GB GPU peak including detectors) gets two images per tag:

1. the tag cropped from the **full-resolution** photo, enlarged if small, so digits are sharp;
2. a context crop with the tag outlined in red and the candidates numbered in blue.

It returns one JSON object: `is_price_tag`, `description`, `price`, `was_price`, `currency`,
`multi_buy`, `product` (one number) and `brand`. Tags are batched 8 at a time. Detections the
model marks as not a price tag (notices, warning labels, stickers) are dropped. If it picks no
valid product, the candidate overlapping the tag most is used (`matched_by = geometry`).

### 2.4 Checking the product (`PRODUCT_PROMPT`, `match_score`)

The chosen product is cropped at full resolution and read **without the tag text**: brand,
name, variant, size. Code then compares that reading with the tag description:

| Evidence | Score |
|---|---|
| brand found on the tag (fuzzy, also across two joined tag words) | +1 |
| a distinctive name or variant word found on the tag | +1 |
| neither | -1 |
| SPF agrees / conflicts | +1 / -2 |
| size agrees / conflicts | +1 / -0.5 |

Score of 1 or more is verified, below 0 a mismatch, in between unsure. Tag text that is only
numbers or promo words ("449", "2 for 1") is unsure. On a mismatch the two nearest other
candidates are read the same way and the match switches only to one with a higher score.

### 2.5 Facings and cleaning

From the matched product, neighbours in the same row, adjacent, of similar height (0.7 to 1.4x)
and similar colour (histogram intersection at least 0.55) are added; the union becomes the
product box. `src/validator.py` converts price text to numbers and fills the currency from the
symbol (£, €, zł, ₩/원). It accepts two-decimal prices (`5,95 €`, `£1.25`), pence (`85p`),
whole prices of any size with a currency mark (`129 zł`, `₩30,000`, `30,000원`) and, when the
currency is KRW, won grouped in thousands (`30,000`, `2.100`). Bare numbers without a mark
(`146`) are rejected, because tags also carry article numbers, sizes and pack counts. Unit prices
(`/kg`, "per"), offers ("2 for") and a was-price not higher than the price are dropped too. The
model's original text is kept in `price_text` so a rejected price can be checked.

## 3. How the design was reached

Each step below was measured on the test photos before it was kept.

| Step | Finding | Decision |
|---|---|---|
| Original: one Qwen3-VL call on the whole photo, 8-bit, EasyOCR rotation check | 45.6 s on 01_01; found 1 to 2 tags per shelf | replaced |
| 8-bit to 4-bit nf4 | model step 3.5 to 4x faster (45.6 s to 13.3 s); 8-bit also overflowed GPU memory once (402 s) | nf4 for the whole-photo model |
| Detect tags first, read each crop | 13 of 13 tags found on 06_01, in 6 to 18 s | the current design |
| VLM picks *all* matching products | 0.8B model picked almost every candidate; boxes spanned whole shelves | pick **one**, then add look-alike neighbours |
| Candidates limited to between neighbouring tags | removes products belonging to other tags | kept |
| Qwen3.5-0.8B vs Qwen3-VL-2B (5 photos) | 2B matched 13/13 on 06_01 vs several errors for 0.8B; similar total time | 2B |
| Product detector input 1600/1280/960/640/416/320 px | fewer products at larger sizes (SKU-110K shows small products; these photos are close-ups) | 416 |
| Product check shown the tag text | confirmed 49 of 49 matches, copied the tag text | read the product **blind** |
| Brand missing from tag = mismatch | 846 of 849 mismatches were only this; many tags omit the brand | brand missing is neutral, name words count |
| Price rules only EUR/GBP/PLN with decimals | Korean and Notino stores read 0 to 28% of prices although the tags were read | accept whole prices with a currency mark and KRW; 13/14/16 re-run: 84%, 86%, 58% |

## 4. Evaluation

There are no ground-truth labels yet (`labels/labels.csv` is a pre-filled template for 12
photos). The numbers below are therefore **proxy scores**: they show how often the system is
self-consistent, not how often a price is correct.

### 4.1 Settings compared on all 180 photos

| | 2B, products at 416 px | 2B, products at 640 px |
|---|---|---|
| Tags found | 1948 | 1966 |
| Price read | 86.1% | 86.2% |
| Product match verified | 55.4% | 54.8% |
| Mismatch | 23.7% | 24.9% |
| Price read and match verified | 49.4% | 49.3% |
| Seconds per photo (same 97 photos) | 19.3 | 18.5 |

The two are equal within noise; 416 is the default. A 960 px and a 0.8B run were cancelled.
This comparison was made before the price rules were widened (see 4.2); with the 30 affected
photos re-run, 416 reads a price on **91.0%** of 1950 tags (verified 55.3%, mismatch 23.4%).

### 4.2 By store (416 px; folders 13, 14, 16 after the price-rule change)

| Store folder | Tags/photo | Price read | Verified | Mismatch | Photos without tags | s/photo |
|---|---|---|---|---|---|---|
| 01 Food (UK) | 2.4 | 96% | 67% | 25% | 1 | 8.6 |
| 02 Food | 3.2 | 94% | 78% | 16% | 2 | 7.1 |
| 03 Mercadona (ES) | 4.5 | 76% | 42% | 40% | 0 | 11.9 |
| 04 Non-food (close-ups) | 1.0 | 100% | 20% | 60% | 8 | 1.9 |
| 05 Non-food | 11.2 | 91% | 57% | 30% | 1 | 20.2 |
| 06 (ES, Catalan tags) | 28.6 | 95% | 74% | 14% | 0 | 48.9 |
| 07 Kaas Frischdienst (DE) | 9.2 | 95% | 37% | 45% | 0 | 15.0 |
| 08 2 Bruder (DE) | 15.6 | 88% | 66% | 27% | 1 | 23.7 |
| 09 Action (NL) | 23.7 | 91% | 59% | 24% | 0 | 40.5 |
| 10 Hesselink (NL) | 8.5 | 95% | 46% | 24% | 0 | 12.8 |
| 11 Kruidvat (NL) | 25.0 | 92% | 33% | 16% | 0 | 41.5 |
| 12 Normal (NL) | 9.4 | 89% | 57% | 28% | 1 | 15.7 |
| 13 Food (KR) | 1.9 | 84% | 37% | 0% | 4 | 4.2 |
| 14 Non-food (KR) | 9.5 | 86% | 22% | 20% | 2 | 14.2 |
| 15 Hebe (PL) | 16.8 | 93% | 68% | 17% | 0 | 25.7 |
| 16 Notino (PL) | 5.0 | 58% | 60% | 18% | 1 | 11.3 |
| 17 Rossmann (PL) | 4.6 | 91% | 74% | 11% | 0 | 11.1 |
| 18 Wibra (NL) | 14.9 | 95% | 54% | 40% | 1 | 22.8 |

Speed: median 10.2 s per photo, 90th percentile 46 s, maximum 128 s (81 tags); about 1.75 s per
tag. 99 matches were switched by the product check, 13 fell back to geometry.

### 4.3 What the numbers show

- **Price reading is strong:** 84 to 96% of tags in every store except Mercadona (76%) and
  Notino (58%).
- **Notino (16) still loses prices printed without a currency mark** (`146`, `225`). Accepting
  bare numbers would also accept article numbers, so these stay rejected. Before the rule change
  the Korean stores read 0 and 18% and Notino 28%: a rule limitation, not a model one.
- **Close-ups (04) usually have no shelf tag**, so the detector rightly finds nothing.
- **Matching is the weakest part on dense shelves** with near-identical products (07, 11, 18):
  many tags show abbreviated names, and the product detector merges or misses bottles.

## 5. Limitations and next steps

1. **Prices without a currency mark** (`146` at Notino): accept a bare number only when it is
   the largest number in the tag's price area, or ask the model for the price position.
2. **No tags found:** fall back to reading the whole photo when the detector finds none.
3. **Real accuracy:** label the 12-photo subset and score with `scripts/score.py`; the
   proxy scores cannot separate settings as close as 416 and 640.
4. **Orientation:** photos without EXIF orientation are not rotated.
5. **Speed:** the VLM is about 95% of the time. Options: a smaller crop size, fewer tokens per
   answer, or skipping the product check for tags whose description already names the brand.
6. **Licences:** the tag detector is AGPL-3.0 and the product detector follows SKU-110K's
   research terms; a commercial version needs replacements trained on permissive data.
