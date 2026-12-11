"""
OncoScan - Streamlit app (premium dark/gold UI)
Run:   pip install -r requirements.txt
       streamlit run app.py
Needs in the same folder: breast_cancer_model.pkl, model.json
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="OncoScan — Breast Tissue Analysis", page_icon="🎗️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Inter:wght@300;400;500;600&display=swap');
:root{--gold:#d8b878;--gold2:#f3dfae;--rose:#e0607a;--mint:#5fd3a6;--muted:#9a9aa8;--line:rgba(255,255,255,.09)}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,sans-serif}
.stApp{background:radial-gradient(1100px 650px at 85% -10%,#1a1530 0%,transparent 60%),#07080d;color:#ecebe6}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1200px;padding-top:2rem}
.brand{font-family:'Cormorant Garamond',serif;font-size:1.7rem;font-weight:600;letter-spacing:.04em}
.brand span{color:var(--gold);margin-right:6px}
.eyebrow{font-size:.72rem;letter-spacing:.28em;text-transform:uppercase;color:var(--gold);margin-bottom:10px}
.hero h1{font-family:'Cormorant Garamond',serif;font-weight:600;font-size:4.2rem;line-height:1.02;margin:0 0 14px;color:#ecebe6}
.hero h1 em{font-style:italic;background:linear-gradient(110deg,var(--gold),var(--gold2) 50%,var(--gold));-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:var(--muted);font-weight:300;max-width:620px;font-size:1.05rem}
.stat-row{display:flex;gap:14px;flex-wrap:wrap;margin:28px 0 10px}
.stat{padding:16px 26px;border:1px solid var(--line);border-radius:16px;background:rgba(255,255,255,.04);min-width:140px}
.stat b{display:block;font-family:'Cormorant Garamond',serif;font-size:2rem;color:var(--gold2);font-weight:600}
.stat span{font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;color:var(--muted)}
h2.sec{font-family:'Cormorant Garamond',serif;font-size:1.9rem;font-weight:600;margin:.2rem 0 0;color:#ecebe6}
.muted{color:var(--muted);font-size:.85rem}
/* inputs */
div[data-testid="stNumberInput"] label p{font-size:.7rem!important;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)!important}
div[data-testid="stNumberInput"] input{background:rgba(0,0,0,.35)!important;color:#ecebe6!important}
div[data-testid="stNumberInput"]>div>div{border-radius:12px;border-color:var(--line)}
/* tabs */
button[data-baseweb="tab"] p{font-size:.9rem;font-weight:500}
button[data-baseweb="tab"][aria-selected="true"] p{color:var(--gold2)}
div[data-baseweb="tab-highlight"]{background:var(--gold)!important}
/* buttons */
.stButton>button{border-radius:999px;border:1px solid rgba(216,184,120,.4);background:rgba(216,184,120,.08);color:var(--gold2);font-weight:500;padding:.45rem 1.1rem}
.stButton>button:hover{border-color:var(--gold);color:#fff;background:rgba(216,184,120,.2)}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#f3dfae,#d8b878 55%,#b8934f);color:#17120a;border:0;font-weight:600;padding:.7rem 1rem;box-shadow:0 10px 34px -10px rgba(216,184,120,.65)}
.stButton>button[kind="primary"]:hover{color:#17120a;transform:translateY(-1px)}
/* result card */
.result{border:1px solid var(--line);border-radius:26px;padding:30px 26px;background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.02));text-align:center}
.ring{width:210px;height:210px;border-radius:50%;margin:10px auto 8px;display:flex;align-items:center;justify-content:center}
.ring-in{width:170px;height:170px;border-radius:50%;background:#0b0c14;display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring-in b{font-family:'Cormorant Garamond',serif;font-size:2.8rem;font-weight:600;line-height:1}
.ring-in small{font-size:.6rem;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);margin-top:6px}
.verdict{font-family:'Cormorant Garamond',serif;font-size:2.4rem;font-weight:600;margin:6px 0 0}
.good{color:var(--mint)} .bad{color:var(--rose)}
.fh{text-align:left;font-size:.72rem;letter-spacing:.2em;text-transform:uppercase;color:var(--gold);margin:22px 0 10px}
.factor{display:flex;justify-content:space-between;font-size:.8rem;text-align:left;margin-top:10px}
.factor span:last-child{color:var(--muted)}
.bar{height:5px;background:rgba(255,255,255,.07);border-radius:5px;overflow:hidden;margin-top:4px}
.bar i{display:block;height:100%;border-radius:5px}
.up{background:linear-gradient(90deg,#b94562,#e0607a)} .down{background:linear-gradient(90deg,#2f9c78,#5fd3a6)}
.empty{border:1px dashed rgba(216,184,120,.35);border-radius:26px;padding:70px 20px;text-align:center;color:var(--muted)}
.empty h3{font-family:'Cormorant Garamond',serif;font-size:1.6rem;color:#ecebe6}
.metrics{display:flex;gap:14px;flex-wrap:wrap;margin-top:18px}
.metric{flex:1;min-width:150px;padding:24px 14px;border:1px solid var(--line);border-radius:20px;background:rgba(255,255,255,.04);text-align:center}
.metric b{font-family:'Cormorant Garamond',serif;font-size:2.3rem;font-weight:600;background:linear-gradient(120deg,var(--gold2),var(--gold));-webkit-background-clip:text;background-clip:text;color:transparent}
.metric span{display:block;font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;color:var(--muted)}
.warn{padding:14px 18px;border-left:3px solid var(--gold);background:rgba(216,184,120,.07);border-radius:0 12px 12px 0;font-size:.9rem}
footer{visibility:hidden} #MainMenu{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model
@st.cache_resource
def load_assets():
    model = joblib.load(os.path.join(BASE, "breast_cancer_model.pkl"))
    with open(os.path.join(BASE, "model.json")) as f:
        info = json.load(f)
    return model, info

model, info = load_assets()
FEATURES = info["features"]
scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
GROUPS = {"Mean": "_mean", "Standard Error": "_se", "Worst": "_worst"}


def pretty(f):
    for s in ("_mean", "_se", "_worst"):
        if f.endswith(s):
            return f[: -len(s)].replace("_", " ")
    return f.replace("_", " ")


def group_name(f):
    return "mean" if f.endswith("_mean") else "se" if f.endswith("_se") else "worst"


def predict(values):
    """values: list of 30 floats -> dict (same maths as the .pkl pipeline)."""
    row = pd.DataFrame([values], columns=FEATURES)
    p = float(model.predict_proba(row)[0, 1])
    impacts = scaler.transform(row)[0] * clf.coef_[0]
    top = np.argsort(-np.abs(impacts))[:6]
    return {
        "label": "Malignant" if p >= 0.5 else "Benign",
        "p": p,
        "conf": max(p, 1 - p),
        "factors": [(FEATURES[i], float(impacts[i])) for i in top],
    }


# ------------------------------------------------------------------ state helpers
def key(i):
    return f"f_{i}"


def load_sample(kind):
    s = info["samples"][kind]
    for i, f in enumerate(FEATURES):
        st.session_state[key(i)] = float(s[f])
    st.session_state.pop("result", None)
    st.session_state.pop("err", None)


def clear_all():
    for i in range(len(FEATURES)):
        st.session_state[key(i)] = None
    st.session_state.pop("result", None)
    st.session_state.pop("err", None)


def analyze():
    vals = [st.session_state.get(key(i)) for i in range(len(FEATURES))]
    missing = [f"{pretty(FEATURES[i])} ({group_name(FEATURES[i])})" for i, v in enumerate(vals) if v is None]
    if missing:
        more = f" and {len(missing) - 4} more" if len(missing) > 4 else ""
        st.session_state["err"] = f"Please fill every field. Missing: {', '.join(missing[:4])}{more}."
        st.session_state.pop("result", None)
    else:
        st.session_state.pop("err", None)
        st.session_state["result"] = predict([float(v) for v in vals])


# ------------------------------------------------------------------ header / hero
m = info["metrics"]
pct = lambda v: f"{v * 100:.1f}%"
st.markdown('<div class="brand"><span>◈</span>OncoScan</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="hero" style="padding:46px 0 10px">
  <div class="eyebrow">Precision Diagnostics · Machine Learning</div>
  <h1>Clarity from <em>every</em> cell.</h1>
  <p>A logistic-regression classifier trained on 569 fine-needle aspirate samples. Enter nuclear
  measurements and receive an instant, explainable benign / malignant assessment.</p>
  <div class="stat-row">
    <div class="stat"><b>{pct(m['accuracy'])}</b><span>Test accuracy</span></div>
    <div class="stat"><b>30</b><span>Features</span></div>
    <div class="stat"><b>569</b><span>Samples</span></div>
  </div>
</div>
""", unsafe_allow_html=True)
st.write("")

# ------------------------------------------------------------------ workspace
left, right = st.columns([1.6, 1], gap="large")

with left:
    st.markdown('<h2 class="sec">Cell Nuclei Measurements</h2><p class="muted">30 computed features from a digitised image</p>',
                unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    b1.button("Load benign sample", on_click=load_sample, args=("benign",), use_container_width=True)
    b2.button("Load malignant sample", on_click=load_sample, args=("malignant",), use_container_width=True)
    b3.button("Clear", on_click=clear_all, use_container_width=True)

    filled = sum(st.session_state.get(key(i)) is not None for i in range(len(FEATURES)))
    st.progress(filled / 30, text=f"{filled} / 30 fields filled")

    tabs = st.tabs(list(GROUPS))
    for tab, (gname, suffix) in zip(tabs, GROUPS.items()):
        with tab:
            c1, c2 = st.columns(2)
            idx = [i for i, f in enumerate(FEATURES) if f.endswith(suffix)]
            for n, i in enumerate(idx):
                (c1 if n % 2 == 0 else c2).number_input(
                    pretty(FEATURES[i]).title(),
                    min_value=0.0, value=None, step=0.01, format="%.5f",
                    key=key(i),
                    help=f"Typical range {info['min'][i]:.4g} – {info['max'][i]:.4g} (median {info['median'][i]:.4g})",
                )

    st.button("Analyze sample", type="primary", use_container_width=True, on_click=analyze)
    if st.session_state.get("err"):
        st.error(st.session_state["err"])

with right:
    res = st.session_state.get("result")
    if not res:
        st.markdown('<div class="empty"><h3>Awaiting measurements</h3>'
                    '<p>Fill in the values or load a sample,<br>then run the analysis.</p></div>',
                    unsafe_allow_html=True)
    else:
        bad = res["label"] == "Malignant"
        colour = "#e0607a" if bad else "#5fd3a6"
        deg = res["p"] * 360
        mx = max(abs(v) for _, v in res["factors"]) or 1
        factors = "".join(
            f'<div class="factor"><span>{pretty(f).title()} · {group_name(f)}</span>'
            f'<span>{"↑ malignant" if v > 0 else "↓ benign"}</span></div>'
            f'<div class="bar"><i class="{"up" if v > 0 else "down"}" style="width:{abs(v) / mx * 100:.0f}%"></i></div>'
            for f, v in res["factors"]
        )
        st.markdown(f"""
        <div class="result">
          <div class="eyebrow">Assessment</div>
          <div class="ring" style="background:conic-gradient({colour} {deg:.1f}deg, rgba(255,255,255,.08) 0deg)">
            <div class="ring-in"><b>{res['p'] * 100:.1f}%</b><small>malignancy probability</small></div>
          </div>
          <div class="verdict {'bad' if bad else 'good'}">{res['label']}</div>
          <p class="muted">Model confidence {res['conf'] * 100:.1f}%</p>
          <div class="fh">Key contributing factors</div>
          {factors}
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------ performance + disclaimer
st.write("")
st.markdown('<div class="eyebrow" style="margin-top:50px">Model performance</div><h2 class="sec">Held-out test results</h2>',
            unsafe_allow_html=True)
items = [("Accuracy", pct(m["accuracy"])), ("Precision", pct(m["precision"])), ("Recall", pct(m["recall"])),
         ("F1 score", pct(m["f1"])), ("ROC-AUC", f"{m['roc_auc']:.3f}")]
st.markdown('<div class="metrics">' + "".join(f'<div class="metric"><b>{v}</b><span>{k}</span></div>' for k, v in items) + "</div>",
            unsafe_allow_html=True)
st.write("")
st.markdown('<div class="warn"><strong>Educational project only.</strong> This tool is not a medical device and must never '
            'replace evaluation by a qualified clinician. Discuss any health concern with a doctor.</div>',
            unsafe_allow_html=True)
