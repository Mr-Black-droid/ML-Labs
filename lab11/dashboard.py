"""Interactive view of the results. Reads artifacts/ and the test clips.
"""
import json
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from src.data import index_folder, load_config
from src.detect import clip_score, open_session
from src.features import load_wav, log_mel

st.set_page_config(page_title="Pump anomaly detection", layout="wide")
cfg = load_config("configs/pump.yaml")
OUT = Path(cfg["paths"]["artifacts_dir"])
results = json.loads((OUT / "results.json").read_text())
bench_file = OUT / "benchmark.json"
bench = json.loads(bench_file.read_text()) if bench_file.exists() else {}


@st.cache_data(show_spinner="Scoring the test clips (first time only)...")
def score_test(model, modified):          # 'modified' refreshes the cache after retraining
    session = open_session(OUT / f"{model}.onnx")
    test = index_folder(Path(cfg["paths"]["data_dir"]) / "test")
    return pd.DataFrame([{"file": path.name, "path": str(path), "id": mid,
                          "label": "anomaly" if bad else "normal",
                          "score": clip_score(session, path, cfg)} for path, mid, bad in test])


st.title("Pump anomaly detection")
model = st.sidebar.selectbox("Model", list(results), index=len(results) - 1)
machine = st.sidebar.selectbox("Machine ID", sorted(results[model]["per_id"]))
saved = results[model]["thresholds"][machine]

overview, explore, listen = st.tabs(["Model comparison", "Alarm threshold", "Listen to a clip"])

with overview:
    table = pd.DataFrame({name: {**r["mean"], **{k: v for k, v in bench.get(name, {}).items()
                                                 if k in ("size_mb", "total_p95_ms")}}
                          for name, r in results.items()}).T
    st.dataframe(table.style.format("{:.3f}"), use_container_width=True)
    st.subheader("AUC per machine ID")
    per_id = pd.DataFrame([{"model": name, "machine ID": mid, "AUC": v["auc"]}
                           for name, r in results.items() for mid, v in r["per_id"].items()])
    st.altair_chart(alt.Chart(per_id).mark_bar().encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labels=False)), y=alt.Y("AUC:Q", scale=alt.Scale(domain=[0, 1])),
        color="model:N", column="machine ID:N").properties(width=150))

scores = score_test(model, (OUT / f"{model}.onnx").stat().st_mtime)
here = scores[scores["id"] == machine]

with explore:
    low, high = float(here["score"].min()), float(here["score"].max())
    threshold = st.slider("Alarm threshold", low, high, float(np.clip(saved, low, high)),
                          (high - low) / 200, format="%.3f", key=f"{model}-{machine}")
    alarm = here["score"] > threshold
    bad = here["label"] == "anomaly"
    a, b, c = st.columns(3)
    a.metric("Faulty clips caught", f"{alarm[bad].mean():.0%}")
    b.metric("False alarms", f"{alarm[~bad].mean():.0%}")
    c.metric("Threshold used in the report", f"{saved:.3f}")
    st.caption("For exploring the trade-off only. Picking a threshold from these test clips "
               "and reporting its result would overstate how good the model is.")
    left, right = st.columns(2)
    hist = alt.Chart(here[["score", "label"]]).mark_bar(opacity=0.6).encode(
        x=alt.X("score:Q", bin=alt.Bin(maxbins=40), title="anomaly score"),
        y=alt.Y("count()", stack=None, title="clips"), color="label:N")
    line = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeWidth=3).encode(x="t:Q")
    left.altair_chart(hist + line, use_container_width=True)
    fpr, tpr, _ = roc_curve(bad, here["score"])
    curve = alt.Chart(pd.DataFrame({"False alarms": fpr, "Faults caught": tpr})).mark_line().encode(
        x="False alarms:Q", y="Faults caught:Q", order="False alarms:Q")
    dot = alt.Chart(pd.DataFrame({"False alarms": [alarm[~bad].mean()],
                                  "Faults caught": [alarm[bad].mean()]})).mark_point(
        size=150, filled=True).encode(x="False alarms:Q", y="Faults caught:Q")
    right.altair_chart(curve + dot, use_container_width=True)

with listen:
    name = st.selectbox("Test clip", here["file"])
    row = here[here["file"] == name].iloc[0]
    st.audio(row["path"])
    verdict = "ANOMALY" if row["score"] > saved else "normal"
    st.write(f"True label: **{row['label']}** | Model says: **{verdict}** "
             f"(score {row['score']:.3f}, threshold {saved:.3f})")
    f = cfg["features"]
    spec = log_mel(load_wav(row["path"], f["sample_rate"]), f)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.imshow(spec.T, origin="lower", aspect="auto",
              extent=[0, len(spec) * f["hop_length"] / f["sample_rate"], 0, f["n_mels"]])
    ax.set(xlabel="seconds", ylabel="mel band")
    st.pyplot(fig)
    plt.close(fig)
