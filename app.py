"""Run with: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src.pipeline import COLUMNS, load_models, process

st.set_page_config(page_title="Shelf price reader", layout="wide")


@st.cache_resource(show_spinner="Loading models. The first run downloads them.")
def models():
    load_models()


def table(rows):
    frame = pd.DataFrame(rows, columns=COLUMNS)
    # text columns: prices mix numbers with "Not detected"
    for column in ("price", "was_price"):
        frame[column] = frame[column].map(lambda v: f"{v:.2f}" if isinstance(v, float) else v)
    return frame


st.title("Shelf price reader")
st.caption("Tag and product detectors, Qwen3-VL-2B reads each tag and checks its product.")

try:
    models()  # loads once per server start, then comes from the cache
except Exception as error:
    st.error(f"The models could not be loaded: {error}")
    st.stop()

# No type filter, so an unsupported file gets its own error message.
files = st.file_uploader("Upload shelf photos", accept_multiple_files=True)

if st.button("Read prices", type="primary", disabled=not files):
    bar = st.progress(0.0)
    results = []
    for index, file in enumerate(files):
        bar.progress(index / len(files), text=f"Reading {file.name} ({index + 1} of {len(files)})")
        results.append(process(file.name, file.getvalue()))
    bar.progress(1.0, text=f"Finished {len(files)} file(s)")
    st.session_state.results = results

results = st.session_state.get("results")
if results:
    rows = [row for result in results for row in result["rows"]]
    failed = [result for result in results if result["error"]]
    st.subheader("All photos")
    seconds = sum(result["seconds"] for result in results)
    st.write(f"{len(results) - len(failed)} read, {len(failed)} failed, {seconds:.0f} seconds.")
    for result in failed:
        st.error(f"{result['photo']}: {result['error']}")
    if rows:
        combined = table(rows)
        st.dataframe(combined, hide_index=True)
        left, right = st.columns(2)
        left.download_button("Download CSV", combined.to_csv(index=False).encode("utf-8-sig"),
                             "results.csv", "text/csv")
        right.download_button("Download JSON", json.dumps(rows, ensure_ascii=False, indent=2),
                              "results.json", "application/json")
    for result in results:
        if result["error"]:
            continue
        st.subheader(result["photo"])
        st.image(result["image"], caption="Red: price tag. Blue: product.")
        st.dataframe(table(result["rows"]), hide_index=True)