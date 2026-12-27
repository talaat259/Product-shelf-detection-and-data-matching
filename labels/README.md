# Labelling the test subset

`labels.csv` holds what the current pipeline predicted for 12 photos (one row per tag).
`images/` shows each photo with tags in red and matched products in blue, numbered alike:
row `tag_no` 3 is red box 3.

For each photo, open its image and go through its rows:

| Situation | What to do |
|---|---|
| Row is right | set `status` to `ok` |
| Row has a wrong value | correct `price`, `was_price` or `brand`, then set `status` to `ok` |
| Red box is not a price tag (sign, sticker, label) | delete the row |
| A price tag has no red box (missed) | add a row with `price`, `was_price`, `brand`, and `status` = `missed` |

- `price` and `was_price` are numbers with a dot: `6.95`. Leave `was_price` empty if there is none.
- `brand` is the brand on the product the tag belongs to. Leave empty if you cannot tell.
- `description` and `note` are not scored; use `note` for anything worth remembering.
- A photo is scored only when every one of its rows has a `status`, so half-done photos are skipped.

Then run: `python -m scripts.score`
