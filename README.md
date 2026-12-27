
# Shelf Price Reader

Reads shelf-edge price tags in a store photo and matches each tag to the product it belongs to. For every tag, it returns the price, the crossed-out ("was") price, promotions, the brand and product name from the packaging, and whether the match was verified.

A web app displays each photo with tags highlighted in red and their matched products in blue. Results can be exported as CSV or JSON.

The application runs locally on a single NVIDIA GPU (tested on an 8 GB RTX 4060 Laptop). It uses two YOLO detectors to identify price tags and products, and a small vision-language model (Qwen3-VL-2B) to read each tag and verify its corresponding product.

See [docs/technical_note.md](docs/technical_note.md) for details about the architecture, implementation, and evaluation.

# System Design 

<img width="526" height="650" alt="image" src="https://github.com/user-attachments/assets/2e8d04b2-378b-427c-ae3f-d9bf67080cdb" />


## Requirements

- Windows or Linux
- **Python 3.14**
- **NVIDIA GPU** with at least 6 GB of VRAM and a CUDA 13 driver
- Approximately 16 GB of system RAM. Close other resource-intensive applications while running.
- Internet connection for the first run only. Approximately 5 GB of model files will be downloaded into the Hugging Face cache.

## Installation

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), upload one or more photos (JPG, JPEG, PNG, or HEIC), and click **Read prices**.

The first startup takes approximately 15–30 seconds while the models load.

Processing time:
- Median: approximately 10 seconds per photo.
- Large shelves (50+ tags): up to approximately one minute.

## Output

The application generates one row per detected price tag.

| Column | Description |
|---|---|
| `photo`, `product_no` | Source filename and product number drawn on the image (red tag box = blue product box). |
| `brand` | Brand identified from the product packaging. |
| `description` | Product name printed on the price tag. |
| `product_name` | Product name, variant, and size identified from the packaging. |
| `price` | Current single-item price, or `Not detected`. |
| `price_text` | Original price text returned by the model before normalization. |
| `was_price` | Crossed-out or previous price, if higher than the current price. |
| `currency` | Currency code: `EUR`, `GBP`, `PLN`, or `KRW`. |
| `promo` | `True` when a previous price or multi-buy offer is detected. |
| `verified` | `True` if the packaging agrees with the price tag; `False` if it does not; empty if uncertain. |
| `confidence` | `medium` when a price is read from a clear tag and the product match is verified; otherwise `low`. |

## Batch Processing and Evaluation

```bash
# Process every photo in Test_Photos
python -m scripts.run_all NAME

# Run multiple configurations sequentially using memory-safe chunks
python -m scripts.sweep

# Compare runs (accuracy on labeled data and proxy scores on all data)
python -m scripts.score
```

Predictions are saved to:

```text
runs/NAME/predictions.jsonl
```

The `run_all` script supports resuming interrupted runs.

To evaluate actual accuracy, populate `labels/labels.csv` following the instructions in [labels/README.md](labels/README.md).

## Configuration

All settings are optional and can be configured through environment variables before starting the application.

| Variable | Default | Description |
|---|---|---|
| `LITE_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Vision-language model used to read tags and products. `Qwen/Qwen3.5-0.8B` is a lighter but less accurate alternative. |
| `LITE_BATCH` | `8` | Number of tags processed per GPU batch. Reduce this value if GPU memory is insufficient. |
| `PRODUCT_IMGSZ` | `416` | Product detector input resolution. Both 416 and 640 were tested with similar results; larger resolutions performed worse. |
| `PRODUCT_CONF` | `0.25` | Confidence threshold for product detection. |
| `PRODUCT_WEIGHTS` | `weights/sku110k-yolo11-s640.pt` | Product detector weights file. |
| `LITE_SIMILAR` | `0.55` | Similarity threshold for grouping neighboring products with the matched product. |

## Project Structure

```text
app.py              Streamlit application
src/pipeline.py     Processes one photo and returns rows and an annotated image.
                    Errors are returned rather than raised.
src/lite.py         Tag reading, candidate product identification,
                    matching, and product verification.
src/detector.py     YOLO-based object detection models.
src/validator.py    Converts model outputs into structured values,
                    validates prices and bounding boxes, and rejects implausible results.
scripts/            Batch processing, configuration sweeps, and evaluation.
labels/             Labeling templates and annotated images for 12 test photos.
runs/               Saved predictions from batch processing.
docs/               Technical documentation and self-assessment.
```

## Models and Licences

| Model | Purpose | Licence |
|---|---|---|
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Reads price tags and product packaging. | Apache-2.0 |
| [openfoodfacts/price-tag-detection](https://huggingface.co/openfoodfacts/price-tag-detection) (YOLO11x) | Detects shelf-edge price tags. | **AGPL-3.0** |
| [chistopat/sku110k-yolo11-object-detector](https://huggingface.co/chistopat/sku110k-yolo11-object-detector) (YOLO11s) | Detects products on shelves. | Other: follows the **SKU-110K dataset terms** (research). |

**Licensing notice:** The detector licences may restrict commercial use and distribution. Review the applicable model and dataset licence terms before using this project outside research or evaluation.



- **Image orientation:** Orientation correction relies exclusively on EXIF metadata. Sideways photos without EXIF orientation information may produce poor results.
- **Small and dense print:** Text on crowded shelves can be misread. The `verified` and `confidence` fields help identify uncertain results, but they do not guarantee that a detected price is correct.

  # Output Sample: 

<img width="747" height="822" alt="total" src="https://github.com/user-attachments/assets/99d94361-0c29-45c1-8239-72def53d8078" />
<img width="1587" height="177" alt="adwal" src="https://github.com/user-attachments/assets/536aa37e-820a-42f8-aa2a-590fa35726ba" />







