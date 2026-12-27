# Self-assessment

## What works well

- **Finding tags.** A dedicated tag detector finds far more tags than asking a VLM to find them
  in the whole photo: 13 of 13 on a dense sun-cream shelf where the first version found 1 or 2.
- **Reading prices:** 91% of detected tags get a price across all 180 photos (EUR, GBP, PLN
  and KRW), including crossed-out prices and multi-buy offers.
- **Runs on a laptop.** One 8 GB GPU, about 5.4 GB used, median 10 s per photo. One bad file
  never stops a batch; errors are returned per photo.
- **Matching tags to products** on ordinary shelves. Splitting the job helped most: geometry
  limits the candidates, the VLM chooses one, colour and size add the identical neighbours.
- **A product check that can disagree.** Reading the packaging without seeing the tag, then
  comparing in code, flags doubtful rows (about 24%) instead of rubber-stamping every match.
- **Decisions were measured, not guessed.** Each change in the technical note was tested on
  the photos first, and several of my expectations turned out wrong (a larger product-detector
  input made detection *worse*; the first product check approved every match).

## What does not work yet

- **No real accuracy figure.** There are no ground-truth labels, so all results are proxy
  scores. The labelling template exists for 12 held-out photos but is not filled in. This is
  the biggest gap: I cannot yet say what share of output prices is correct.
- **Prices without a currency mark** (`146`) are still rejected, so Notino reads only 58% of
  prices. Widening the rules for won and whole prices raised the Korean stores from 0 and 18%
  to 84 and 86%, and all photos from 86.1% to 91.0%.
- **12% of photos return nothing** because the tag detector finds no tag, with no fallback.
- **Dense shelves of near-identical products** (sauce bottles, hair products) still give many
  wrong matches and garbled descriptions; small print on those tags is hard for a 2B model.
- **Confidence is coarse:** `medium` or `low`, never a calibrated probability.
- **Licences:** both detectors come with restrictive terms (AGPL-3.0, SKU-110K research
  terms), which rules out commercial use as it stands.

## What I would do next, in order

1. Fill in the 12-photo labels and report real price precision and recall.
2. Handle prices printed without a currency mark, without accepting article numbers.
3. Read the whole photo when the tag detector finds nothing.
4. Use the labels to tune the product check's thresholds instead of hand-set scores.
5. Replace the detectors with permissively licensed ones, or train on own labelled photos.

## Process notes

- The work went through four architectures (whole-photo VLM, tag crops, tag plus product
  detection, plus blind product check); each was kept or dropped on measured results.
- Running 180 photos per setting on a 16 GB laptop needed memory-safe batch runs: chunks of
  photos in fresh processes, with a watchdog, after two runs were stopped for low memory.
- Code that was no longer used (the whole-photo mode, EasyOCR, empty placeholders) was moved
  to an archive, and `requirements.txt` was verified by installing it into a fresh environment
  and running the app.
