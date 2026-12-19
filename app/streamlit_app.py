"""Interactive demo: change an applicant and watch the decision and its reasons.

streamlit run app/streamlit_app.py
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_risk.config import NOT_COLLECTED_AFTER, UNCLEAR, label  # noqa: E402
from credit_risk.model import CreditModel  # noqa: E402

MODEL_PATH = os.getenv("MODEL_PATH", "models/credit_ebm.joblib")
st.set_page_config(page_title="Explainable credit risk", layout="wide")


@st.cache_resource
def load() -> CreditModel:
    return CreditModel.load(MODEL_PATH)


def is_code(value) -> bool:
    """Category values Kaggle anonymised, such as P106_81_188, a55475b1 or a single letter: no one can read them."""
    return isinstance(value, str) and re.fullmatch(r"P\d+_\d+_\d+|[0-9a-f]{8}|[A-Z]", value) is not None


def show(value) -> str:
    """Numbers with at most 2 decimals and thousands separators; empty values as 'unknown'."""
    if value is None or value != value or value == "missing":
        return "unknown"
    if isinstance(value, str):
        return value
    return f"{round(value, 2) + 0:,.2f}".rstrip("0").rstrip(".")


if not Path(MODEL_PATH).exists():
    st.error(f"No model at {MODEL_PATH}. Train one first: python -m credit_risk.train --data data/applications.parquet")
    st.stop()
m = load()

st.title("Should we approve this loan, and why?")
st.caption("A fully explainable model (EBM). Every reason shown is an exact part of the score, not an estimate.")
st.caption(f"Model version: {m.version} ({Path(MODEL_PATH).name})")

order = np.argsort(m.ebm.term_importances())[::-1]
readable = [c for c in m.features if c not in UNCLEAR and not any(is_code(v) for v in m.categories.get(c, []))]
editable = [m.features[i] for i in order if m.features[i] in readable][:8]
record = {}
with st.sidebar:
    st.header("Applicant")
    st.write("The 8 most important features with a clear meaning. All others use typical values.")
    for c in editable:
        code = f"Original code: `{c}`"
        if c in m.categorical:
            options = ["missing"] + m.categories[c]
            start = 0 if c in NOT_COLLECTED_AFTER else options.index(m.modes.get(c, "missing"))
            record[c] = st.selectbox(label(c), options, index=start, format_func=show, help=code)
        else:
            unknown = st.checkbox(f"{label(c)}: unknown", value=c in NOT_COLLECTED_AFTER, key=f"na_{c}", help=code)
            start = float(m.defaults.get(c, 0.0) or 0.0)
            record[c] = None if unknown else st.number_input(label(c), value=start, help=code)
        if c in NOT_COLLECTED_AFTER:
            st.caption(f"Not collected after week {NOT_COLLECTED_AFTER[c]}; the model treats it as missing.")
for c in m.features:
    if c in NOT_COLLECTED_AFTER:
        record.setdefault(c, None)
    elif c not in record:
        record[c] = m.modes.get(c) if c in m.categorical else m.defaults.get(c)

risk = float(m.predict([record])[0])
decision = m.decide([record])[0]
left, mid, right = st.columns(3)
left.metric("Predicted default risk", f"{risk:.1%}")
mid.metric("Decision", decision)
right.metric("Bands", f"approve ≤ {m.low:.1%} · reject ≥ {m.high:.1%}")

reasons = m.explain([record], top=len(m.features))[0]
top = [r for r in reasons if r["feature"] not in UNCLEAR][:10]
shown = {r["feature"] for r in top}
rest = [r for r in reasons if r["feature"] not in shown]
bars = []
for r in top:
    value = "" if is_code(r["value"]) else f" = {show(r['value'])}"
    bars.append((label(r["feature"]) + value, r["feature"], r["effect"]))
if rest:
    vague = sum(r["feature"] in UNCLEAR for r in rest)
    note = f"Includes {vague} without a clear meaning" if vague else "The rest of the model"
    bars.append((f"All {len(rest)} other features", note, sum(r["effect"] for r in rest)))
chart = pd.DataFrame(bars, columns=["reason", "code", "effect"])
chart["Raises risk"] = chart["effect"].where(chart["effect"] > 0)
chart["Lowers risk"] = chart["effect"].where(chart["effect"] <= 0)
chart["effect"] = chart["effect"].map("{:+.3f}".format)

st.subheader("Why: the 10 largest parts with a clear meaning")
st.echarts_chart(
    {
        "legend": {},
        "tooltip": {"formatter": "{b}<br/>{@code}<br/>Effect: {@effect}"},
        "dataset": {"source": chart},
        "xAxis": {"type": "value", "name": "Effect on the score (log-odds)", "nameLocation": "middle", "nameGap": 30},
        "yAxis": {"type": "category", "inverse": True, "axisLabel": {"width": 320, "overflow": "break"}},
        "series": [
            {
                "type": "bar",
                "name": name,
                "stack": "effect",
                "itemStyle": {"color": color},
                "encode": {"x": name, "y": "reason"},
            }
            for name, color in [("Raises risk", "#e5534b"), ("Lowers risk", "#2ea566")]
        ],
    },
    height=120 + 34 * len(chart),
    alt=f"Reasons for the score. Largest: {bars[0][0]}, which {'raises' if top[0]['effect'] > 0 else 'lowers'} risk",
)
base = float(np.ravel(m.ebm.intercept_)[0])
total = base + sum(r["effect"] for r in reasons)
st.caption(
    f"Red raises risk, green lowers it. Added to the model's starting point ({base:.2f}, the same for everyone), "
    f"the bars add up exactly to the score: {total:.2f} in log-odds, which is a risk of {risk:.1%}."
)
st.caption("Demo only. Values start at typical training values; no real applicant data is shown.")
