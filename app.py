import io, json, os, tempfile
import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt, torch
from matplotlib.ticker import MultipleLocator
from core import *

st.set_page_config("CardioScan", "🫀", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700&display=swap');
html, body, h1, h2, h3, p, label {font-family:'Bricolage Grotesque',sans-serif !important}
.hero {padding:28px 32px;border:1px solid #efb7c2;border-radius:6px;margin-bottom:18px;
 background:#fff5f6 linear-gradient(#f3c3cc 1px,transparent 1px) 0 0/100% 20px;
 background-image:linear-gradient(#f6cfd6 1px,transparent 1px),linear-gradient(90deg,#f6cfd6 1px,transparent 1px);background-size:20px 20px}
.hero h1 {font-size:3rem;margin:0;color:#1B2238}
.hero p {margin:4px 0 0;color:#1B2238}
.hero path {stroke:#C81E4A;stroke-width:2.5;fill:none}
</style>
<div class="hero"><h1>CardioScan</h1><p>ECG signal processing and classification for early cardiac abnormality detection</p>
<svg viewBox="0 0 600 60" width="100%" height="60"><path d="M0 40H90q10-14 20 0h20l6 8 10-44 10 52 8-16h30q20-24 40 0H330q10-14 20 0h20l6 8 10-44 10 52 8-16h30q20-24 40 0H600"/></svg></div>""",
    unsafe_allow_html=True)
st.caption("Student research prototype. It is not a medical device and must not be used for diagnosis.")

def demo():
    t = np.arange(10 * FS) / FS
    beat = sum(a * np.exp(-((t % 0.83 - m) / w) ** 2) for a, m, w in
               [(.15, .18, .025), (-.12, .32, .01), (1.1, .35, .012), (-.25, .38, .012), (.3, .6, .05)])
    gains = [.8, 1, .5, -.8, .4, .7, -.5, .6, .8, 1.1, 1, .8]
    return np.stack([g * beat for g in gains], 1)

def read_upload(files):
    ext = {f.name.rsplit(".", 1)[-1].lower(): f for f in files}
    if "csv" in ext:
        x = pd.read_csv(ext["csv"]).values.astype(float)
    elif {"hea", "dat"} <= ext.keys():
        import wfdb
        with tempfile.TemporaryDirectory() as d:
            for f in files:
                open(os.path.join(d, os.path.basename(f.name)), "wb").write(f.getvalue())
            rec = wfdb.rdrecord(os.path.join(d, ext["hea"].name[:-4]))
        if rec.fs != FS: raise ValueError("Use the 500 Hz version (records500).")
        x = rec.p_signal
    else:
        raise ValueError("Upload one CSV, or the .hea and .dat files together.")
    if x.shape != (10 * FS, 12) or not np.isfinite(x).all():
        raise ValueError(f"Expected 5000 rows x 12 leads with no gaps, got {x.shape}.")
    return x

def paper(x):
    fig, axes = plt.subplots(6, 2, figsize=(16, 11), sharex=True, facecolor="#fff7f8")
    t = np.arange(len(x)) / FS
    for i, ax in enumerate(axes.T.ravel()):
        ax.plot(t, x[:, i], color="#1B2238", lw=.8)
        top = max(1.5, np.abs(x[:, i]).max() * 1.1)
        ax.set_ylim(-top, top); ax.set_xlim(0, 10); ax.set_facecolor("#fff7f8")
        ax.xaxis.set_major_locator(MultipleLocator(.2)); ax.yaxis.set_major_locator(MultipleLocator(.5))
        ax.grid(color="#f2b8c3", lw=.6); ax.tick_params(length=0, labelbottom=False, labelleft=False)
        ax.text(.1, top * .7, LEADS[i], weight="bold")
    fig.tight_layout(); return fig

signal_tab, model_tab, results_tab, review_tab = st.tabs(["Analyze an ECG", "Classification", "Test results", "Literature review"])

with signal_tab:
    files = st.file_uploader("PTB-XL record (.hea + .dat) or CSV in mV, 10 s at 500 Hz", accept_multiple_files=True)
    x = None
    try:
        if files: x = read_upload(files)
        elif st.toggle("Show a synthetic demo signal"): x = demo()
    except Exception as e:
        st.error(str(e))
    if x is None:
        st.info("Upload a record to start.")
    else:
        clean = preprocess(x)
        peaks = r_peaks(clean[:, 1])
        if len(peaks) > 2:
            rr = np.diff(peaks) / FS * 1000
            for col, (k, v) in zip(st.columns(3), [("Heart rate", f"{60000/rr.mean():.0f} bpm"),
                    ("Mean RR", f"{rr.mean():.0f} ms"), ("SDNN (10 s, indicative only)", f"{rr.std(ddof=1):.0f} ms")]):
                col.metric(k, v)
        st.pyplot(paper(clean)); plt.close("all")

with model_tab:
    name = st.radio("Model", list(MODELS), horizontal=True)
    path = f"weights/{name}.pt"
    if not os.path.exists(path):
        st.warning(f"{name} is not trained yet. Run train.py to create {path}.")
    elif x is None:
        st.info("Load an ECG in the first tab.")
    elif not files:
        st.info("The demo signal is synthetic, so it is not classified. Upload a real record.")
    else:
        ck = torch.load(path, map_location="cpu")
        m = MODELS[name](); m.load_state_dict(ck["state"]); m.eval()
        z = (clean - np.array(ck["mean"])) / np.array(ck["std"])
        with torch.no_grad():
            probs = torch.sigmoid(m(torch.tensor(z.T[None], dtype=torch.float32)))[0].tolist()
        for c, n, pr, th in zip(CLASSES, NAMES, probs, ck["thresholds"]):
            st.progress(pr, text=f"{n} ({c}): score {pr:.2f}, threshold {th:.2f}" + (" — **detected**" if pr >= th else ""))

with results_tab:
    found = False
    for n in MODELS:
        f = f"weights/{n}_results.json"
        if os.path.exists(f):
            r, found = json.load(open(f)), True
            st.subheader(n)
            st.write(f"Macro-AUROC {r['macro_auroc']:.3f} (95% CI {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f}), macro-F1 {r['macro_f1']:.3f}")
            st.dataframe(pd.DataFrame(r["classes"]).T)
    if not found: st.info("Test metrics appear here after training.")

with review_tab:
    try:
        from docx import Document
        for t in Document("docs/Revue_litterature_ECG_v2.docx").tables:
            rows = [[c.text for c in r.cells] for r in t.rows]
            if rows[0][:2] == ["Réf.", "Article"]:
                df = pd.DataFrame(rows[1:], columns=rows[0])
                q = st.text_input("Search the reviewed articles")
                if q: df = df[df.apply(lambda r: q.lower() in " ".join(r).lower(), axis=1)]
                st.dataframe(df, hide_index=True, use_container_width=True)
                break
    except Exception as e:
        st.error(f"Could not read the review: {e}")
