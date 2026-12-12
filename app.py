"""
SmearScan — AI-assisted preliminary screening of malaria-like parasites in thin blood smear images.
Extended from the PawSmear pipeline: tiling -> Roboflow API -> counting -> risk score
"""
import datetime
import io
import random

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ================= Constants =================
MODELS = {
    "Broad (P. vivax)": {
        "id": "malaria_broadinstitute_relabeled_to_poly_v2/2",
        "desc": "Focused on P. vivax; separates trophozoite / schizont / gametocyte stages",
        "map": 63.1, "precision": 53.3, "recall": 69.5, "images": "1,328",
        "author": "cells",
    },
    "Yata (P. falciparum + P. vivax)": {
        "id": "malaria-final-yata-ptnoo/3",
        "desc": "Covers both P. falciparum and P. vivax across several stages",
        "map": 56.3, "precision": 57.4, "recall": 59.9, "images": "4,779",
        "author": "robo-dataset",
    },
}
BOTH = "Both models combined (recommended)"
NON_PARASITE = {"red blood cell", "leukocyte", "difficult"}
TILE = 640
TARGET_CELL = 28  # red-cell diameter (px) the models respond to best, tuned on test images

FACTS = [
    "Malaria is spread by infected female Anopheles mosquitoes carrying Plasmodium parasites.",
    "In Thailand, malaria is still found in forested and border areas.",
    "P. vivax can hide in the liver for months and cause relapses later.",
    "Blood smear microscopy is still the standard malaria test used worldwide.",
    "Typical symptoms are cycles of fever and chills, headache, and fatigue.",
    "Anopheles mosquitoes mostly bite between dusk and dawn.",
]

st.set_page_config(page_title="SmearScan · AI Malaria Screening", page_icon="🔬", layout="wide")

# ================= Styles =================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input, button, textarea {
    font-family: 'Inter', sans-serif;
}
h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; }
.block-container { padding-top: 1.6rem; max-width: 1200px; }

.hero {
    background: linear-gradient(135deg, #7b1e3a 0%, #b23a5b 55%, #e0748f 100%);
    border-radius: 22px; padding: 34px 38px; color: #fff; margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(123, 30, 58, .25); position: relative; overflow: hidden;
}
.hero::after {
    content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
    border-radius: 50%; background: rgba(255,255,255,.10);
}
.hero h1 { color: #fff !important; font-size: 2.5rem; margin: 0 0 6px 0; }
.hero p { font-size: 1.1rem; opacity: .95; margin: 0; max-width: 720px; }
.pill {
    display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
    padding: 4px 12px; border-radius: 999px; font-size: .85rem; margin: 14px 8px 0 0;
}

.card {
    background: #ffffff; border: 1px solid #f0dde3; border-radius: 16px; padding: 20px 22px;
    box-shadow: 0 2px 10px rgba(0,0,0,.04); height: 100%;
}
.card h4 { margin: 4px 0 8px 0; color: #7b1e3a; }
.card p { margin: 0; color: #444; font-size: .97rem; }
.step-num {
    width: 34px; height: 34px; border-radius: 50%; background: #b23a5b; color: #fff;
    display: flex; align-items: center; justify-content: center; font-weight: 700; font-family: 'Poppins';
}
.section-title { font-family: 'Poppins'; font-size: 1.45rem; font-weight: 600; color: #7b1e3a; margin: 8px 0 12px 0; }

.result-box { border-radius: 16px; padding: 18px 22px; margin: 6px 0 14px 0; }
.result-box .lvl { font-family: 'Poppins'; font-size: 1.5rem; font-weight: 700; }

.stat {
    background: #fff; border: 1px solid #f0dde3; border-radius: 14px; padding: 14px 16px; text-align: center;
}
.stat .v { font-family: 'Poppins'; font-size: 1.9rem; font-weight: 700; color: #7b1e3a; line-height: 1.2; }
.stat .l { font-size: .9rem; color: #666; }

.warn-red { background: #fdecec; border-left: 6px solid #d64545; border-radius: 12px; padding: 14px 18px; }
.footer { text-align: center; color: #888; font-size: .85rem; margin-top: 36px; padding: 18px 0; border-top: 1px solid #eee; }

[data-testid="stSidebar"] { background: #fbf4f6; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #fbf0f3; border-radius: 10px 10px 0 0; padding: 8px 18px; font-family: 'Poppins';
}
.stTabs [aria-selected="true"] { background: #b23a5b !important; color: #fff !important; }
div.stButton > button[kind="primary"], div.stDownloadButton > button {
    border-radius: 12px; font-family: 'Poppins'; font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ================= Core functions =================
def secret_key():
    try:
        return st.secrets["ROBOFLOW_API_KEY"]
    except Exception:
        return ""


def get_api_key():
    key = secret_key() or st.session_state.get("api_key", "")
    return key.strip().strip('"').strip("'")


def infer_bytes(model_id, img_bytes, api_key, confidence, overlap):
    r = requests.post(
        f"https://detect.roboflow.com/{model_id}",
        params={"api_key": api_key, "confidence": confidence, "overlap": overlap},
        files={"file": ("tile.jpg", img_bytes, "image/jpeg")},
        timeout=60,
    )
    r.raise_for_status()
    return r.json().get("predictions", [])


def infer_tiled(model_id, img, api_key, confidence, overlap, progress=None):
    W, H = img.size
    tiles = [(l, t) for t in range(0, H, TILE) for l in range(0, W, TILE)]
    preds = []
    for i, (left, top) in enumerate(tiles):
        tile = img.crop((left, top, min(left + TILE, W), min(top + TILE, H)))
        buf = io.BytesIO()
        tile.save(buf, format="JPEG", quality=95)
        for p in infer_bytes(model_id, buf.getvalue(), api_key, confidence, overlap):
            p = dict(p)
            p["x"] += left
            p["y"] += top
            preds.append(p)
        if progress:
            progress.progress((i + 1) / len(tiles), text=f"Analyzing tile {i + 1}/{len(tiles)}")
    return preds


def is_parasite(cls):
    return cls.strip().lower() not in NON_PARASITE


def iou(a, b):
    ax0, ay0, ax1, ay1 = a["x"] - a["width"] / 2, a["y"] - a["height"] / 2, a["x"] + a["width"] / 2, a["y"] + a["height"] / 2
    bx0, by0, bx1, by1 = b["x"] - b["width"] / 2, b["y"] - b["height"] / 2, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0


def merge_models(preds):
    """Combine two models: overlapping parasite boxes count once; red blood cells come from the model that found more."""
    para = sorted([p for p in preds if is_parasite(p["class"])], key=lambda p: -p["confidence"])
    kept = []
    for p in para:
        if all(iou(p, k) < 0.3 for k in kept):
            kept.append(p)
    by_model = {}
    for p in preds:
        if not is_parasite(p["class"]):
            by_model.setdefault(p["model"], []).append(p)
    cells = max(by_model.values(), key=len) if by_model else []
    return kept + cells


def estimate_cell_diameter(img):
    """Estimate the typical red-blood-cell diameter (px): foreground mask -> fill holes -> median chord length."""
    w, h = img.size
    f = min(1.0, 800 / max(w, h))
    small = img.resize((max(1, int(w * f)), max(1, int(h * f)))) if f < 1 else img
    a = np.asarray(small.convert("RGB"), dtype=np.float32)
    lum = a.mean(axis=2)
    bg = np.median(a[lum >= np.percentile(lum, 85)], axis=0)
    diff = np.abs(a - bg).sum(axis=2)
    hist, edges = np.histogram(diff, bins=128)
    p = hist / max(hist.sum(), 1)
    c = (edges[:-1] + edges[1:]) / 2
    w0, m = np.cumsum(p), np.cumsum(p * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    if not np.isfinite(sb).any():
        return None
    mask = diff > c[np.nanargmax(sb)]
    # fill holes (pale cell centres): flood the background from the border, anything left is a hole
    bgimg = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).copy()
    H, W = mask.shape
    seeds = [(x, 0) for x in range(0, W, 8)] + [(x, H - 1) for x in range(0, W, 8)] + \
            [(0, y) for y in range(0, H, 8)] + [(W - 1, y) for y in range(0, H, 8)]
    for s in seeds:
        if bgimg.getpixel(s) == 255:
            ImageDraw.floodfill(bgimg, s, 128)
    filled = np.asarray(bgimg) != 128
    runs = []
    for arr in (filled, filled.T):
        for row in arr:
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            runs.extend((np.where(d == -1)[0] - np.where(d == 1)[0]).tolist())
    runs = np.array([r for r in runs if r >= 4])
    if len(runs) < 20:
        return None
    return float(np.median(runs)) / 0.85 / f


def auto_scale(img):
    d = estimate_cell_diameter(img)
    if not d:
        return 1.0, None
    return round(min(3.0, max(0.35, TARGET_CELL / d)), 2), d


def summarize(preds):
    counts = {}
    for p in preds:
        counts[p["class"]] = counts.get(p["class"], 0) + 1
    rbc = sum(n for c, n in counts.items() if c.strip().lower() == "red blood cell")
    parasites = sum(n for c, n in counts.items() if is_parasite(c))
    pct = parasites / (rbc + parasites) * 100 if (rbc + parasites) else 0.0
    return counts, parasites, rbc, pct


def risk_score(pct, fever, travel, under5, pregnant):
    ai = min(pct * 15, 100)
    extra = (12 if fever else 0) + (12 if travel else 0) + (8 if under5 else 0) + (8 if pregnant else 0)
    return min(round(ai + extra), 100), round(ai), extra


def risk_level(score):
    if score >= 60:
        return "High", "#d64545", "#fdecec", "See a doctor soon for a confirmatory test, such as a repeat smear read by lab staff or a rapid diagnostic test (RDT)."
    if score >= 30:
        return "Moderate", "#d98a1c", "#fdf4e6", "Consult a doctor or a nearby health facility for further testing."
    return "Low", "#2f8f57", "#eaf6ee", "The AI found no malaria-like features in this image, but this does not rule out infection. If fever continues, get a blood test at a health facility."


def draw_boxes(img, preds):
    out = img.copy()
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for p in preds:
        x0, y0 = p["x"] - p["width"] / 2, p["y"] - p["height"] / 2
        x1, y1 = x0 + p["width"], y0 + p["height"]
        if is_parasite(p["class"]):
            d.rectangle([x0, y0, x1, y1], outline=(230, 40, 40), width=3)
            d.text((x0, max(y0 - 16, 0)), f"{p['class']} {p['confidence']:.2f}", fill=(230, 40, 40), font=font)
        else:
            d.rectangle([x0, y0, x1, y1], outline=(60, 200, 90), width=1)
    return out


def build_report(model_name, counts, parasites, rbc, pct, score, level, advice, profile):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    yn = lambda v: "Yes" if v else "No"
    lines = [
        "SmearScan - Preliminary Screening Report",
        f"Date: {now}",
        f"Model: {model_name}",
        "",
        "Patient information",
        f"- Age: {profile['age']} years | Sex: {profile['sex']}",
        f"- Fever / chills: {yn(profile['fever'])}",
        f"- Lives in / travelled to a risk area: {yn(profile['travel'])}",
        f"- Pregnant: {yn(profile['pregnant'])}",
        "",
        "Image findings",
        f"- Malaria-like features: {parasites}",
        f"- Red blood cells counted: {rbc}",
        f"- Estimated parasitemia: {pct:.1f}%",
    ]
    for c, n in sorted(counts.items(), key=lambda x: -x[1]):
        if is_parasite(c):
            lines.append(f"  · {c}: {n}")
    lines += [
        "",
        f"Risk score: {score}/100 ({level})",
        f"Advice: {advice}",
        "",
        "Note: This is a preliminary screening only, not a diagnosis. Results must be confirmed by medical professionals.",
    ]
    return "\n".join(lines)


def card(icon, title, body):
    return f"<div class='card'><div style='font-size:1.8rem'>{icon}</div><h4>{title}</h4><p>{body}</p></div>"


# ================= Sidebar =================
with st.sidebar:
    st.markdown("## 🔬 SmearScan")
    st.caption("AI-assisted preliminary malaria screening")
    st.divider()
    st.markdown("### ⚙️ Settings")
    if not secret_key():
        st.text_input("Roboflow API key", type="password", key="api_key", help="Paste it, then press Enter")
        if get_api_key():
            st.success("API key added ✓")
    model_name = st.selectbox("AI model", [BOTH] + list(MODELS.keys()))
    st.caption("Combines results from both models to reduce missed parasites" if model_name == BOTH
               else MODELS[model_name]["desc"])
    with st.expander("Advanced settings"):
        confidence = st.slider("Minimum confidence (%)", 5, 90, 20, 5,
                               help="Higher = fewer but more certain boxes | Lower = finds more but may make more mistakes")
        overlap = st.slider("Overlap (%)", 10, 80, 30, 5, help="Used to remove overlapping boxes")
        scale_opt = st.select_slider("Resize image before analysis", ["Auto", 0.5, 0.75, 1.0, 1.5, 2.0], value="Auto",
                                     help="Auto measures the cell size and resizes the image so cells match what the models learned from. "
                                          "Pick a number to override it.")
    st.divider()
    st.markdown("### 💡 Did you know?")
    st.info(random.choice(FACTS))
    st.divider()
    st.markdown(
        "<div class='warn-red'><b>🚨 Severe symptoms? Go to a hospital now</b><br>"
        "Drowsiness, confusion, seizures, trouble breathing, dark urine, yellow skin or eyes</div>",
        unsafe_allow_html=True,
    )

# ================= Hero =================
st.markdown(
    """
<div class="hero">
  <h1>🔬 SmearScan</h1>
  <p>AI-assisted screening for malaria-like parasites in thin blood smear images.
  Upload an image, add patient details, and get a preliminary result in seconds.</p>
  <span class="pill">🧠 Object Detection</span>
  <span class="pill">🩸 Plasmodium vivax / falciparum</span>
  <span class="pill">⚡ Results in seconds</span>
</div>
""",
    unsafe_allow_html=True,
)

tab_scan, tab_learn, tab_how, tab_about = st.tabs(
    ["🩺 Screen", "📚 About Malaria", "⚙️ How It Works", "ℹ️ About the Project"]
)

# ================= Tab: Screen =================
with tab_scan:
    col_in, col_profile = st.columns([3, 2], gap="large")
    with col_in:
        st.markdown("<div class='section-title'>① Upload a blood smear image</div>", unsafe_allow_html=True)
        file = st.file_uploader("JPG / PNG — use a Giemsa-stained thin smear with clearly visible cells",
                                type=["jpg", "jpeg", "png"])
        if file:
            st.image(file, caption="Uploaded image", width="stretch")
        else:
            with st.expander("📷 Tips for a good image"):
                st.markdown(
                    "- Use **100x oil immersion** magnification\n"
                    "- Capture an area where cells lie in a **single layer** without overlapping\n"
                    "- Keep the focus sharp and the lighting even, with no shadows\n"
                    "- Avoid images with borders, watermarks, or text on top"
                )
    with col_profile:
        st.markdown("<div class='section-title'>② Patient information</div>", unsafe_allow_html=True)
        with st.container(border=True):
            a1, a2 = st.columns(2)
            age = a1.number_input("Age (years)", 0, 120, 25)
            sex = a2.radio("Sex", ["Male", "Female"], horizontal=True)
            fever = st.checkbox("🌡️ Fever / chills in the past 2 weeks")
            travel = st.checkbox("🌳 Recently visited / lives in a forest or border area")
            pregnant = st.checkbox("🤰 Pregnant") if sex == "Female" else False
            st.caption("This information is only used to calculate the risk score and is not stored.")

    st.write("")
    analyze = st.button("🔍 Analyze image", type="primary", width="stretch", disabled=not file)

    if file and analyze:
        key = get_api_key()
        if not key:
            st.error("Please enter your Roboflow API key in the sidebar first.")
            st.stop()
        img = Image.open(file).convert("RGB")
        bar = st.progress(0.0, text="Starting...")
        try:
            if scale_opt == "Auto":
                scale, cell_d = auto_scale(img)
            else:
                scale, cell_d = float(scale_opt), estimate_cell_diameter(img)
            work = img if scale == 1.0 else img.resize((int(img.width * scale), int(img.height * scale)))
            ids = [m["id"] for m in MODELS.values()] if model_name == BOTH else [MODELS[model_name]["id"]]
            preds = []
            for mid in ids:
                for p in infer_tiled(mid, work, key, confidence, overlap, bar):
                    for k in ("x", "y", "width", "height"):
                        p[k] = p[k] / scale
                    p["model"] = mid.split("/")[0]
                    preds.append(p)
            if model_name == BOTH:
                preds = merge_models(preds)
        except requests.HTTPError as e:
            bar.empty()
            st.error(f"Model request failed ({e.response.status_code}) — check the API key or model name.")
            st.stop()
        except requests.RequestException:
            bar.empty()
            st.error("Could not connect to Roboflow — check your internet connection and try again.")
            st.stop()
        bar.empty()
        st.session_state["result"] = {
            "img": img, "preds": preds, "model": model_name,
            "scale": scale, "scale_mode": scale_opt, "cell_d": cell_d,
            "profile": {"age": age, "sex": sex, "fever": fever, "travel": travel, "pregnant": pregnant},
        }

    if "result" in st.session_state:
        R = st.session_state["result"]
        prof = R["profile"]
        counts, parasites, rbc, pct = summarize(R["preds"])
        score, ai_part, extra = risk_score(pct, prof["fever"], prof["travel"], prof["age"] < 5, prof["pregnant"])
        level, color, bg, advice = risk_level(score)
        unreadable = rbc == 0 and parasites == 0

        st.divider()
        st.markdown("<div class='section-title'>③ Preliminary screening result</div>", unsafe_allow_html=True)

        if unreadable:
            st.markdown(
                "<div class='result-box' style='background:#f1f1f4;border-left:8px solid #777'>"
                "<div class='lvl' style='color:#555'>⚠️ The AI could not read this image</div>"
                "<div style='margin-top:4px'>No red blood cells or parasites were detected, so <b>no conclusion can be made</b>. "
                "The image may differ from what the model was trained on (stain, magnification, size). Try lowering the "
                "<b>minimum confidence</b> or changing <b>Resize image before analysis</b> in Advanced settings, then analyze again.</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='result-box' style='background:{bg};border-left:8px solid {color}'>"
                f"<div class='lvl' style='color:{color}'>{level} risk · {score}/100</div>"
                f"<div style='margin-top:4px'>{advice}</div></div>",
                unsafe_allow_html=True,
            )

        s1, s2, s3, s4 = st.columns(4)
        for col, v, l in [
            (s1, parasites, "Malaria-like features"),
            (s2, rbc, "Red blood cells counted"),
            (s3, f"{pct:.1f}%", "Estimated parasitemia"),
            (s4, f"{score}", "Risk score / 100"),
        ]:
            col.markdown(f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>",
                         unsafe_allow_html=True)
        st.write("")
        st.progress(score / 100)

        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            view = st.radio("Image view", ["With boxes", "Original"], horizontal=True, label_visibility="collapsed")
            shown = draw_boxes(R["img"], R["preds"]) if view == "With boxes" else R["img"]
            st.image(shown, caption="🟥 Red box = malaria-like feature  |  🟩 Green box = blood cell", width="stretch")
        with c2:
            with st.container(border=True):
                st.markdown("**🧫 By species / stage**")
                rows = [{"Species / stage": c, "Count": n}
                        for c, n in sorted(counts.items(), key=lambda x: -x[1]) if is_parasite(c)]
                if rows:
                    st.dataframe(rows, hide_index=True, width="stretch")
                else:
                    st.write("No malaria-like features found")
            with st.container(border=True):
                st.markdown("**🧮 Score breakdown**")
                st.markdown(
                    f"- From image (% × 15, max 100): **{ai_part}**\n"
                    f"- Fever / chills: **+{12 if prof['fever'] else 0}**\n"
                    f"- Risk area: **+{12 if prof['travel'] else 0}**\n"
                    f"- Under 5 years old: **+{8 if prof['age'] < 5 else 0}**\n"
                    f"- Pregnant: **+{8 if prof['pregnant'] else 0}**"
                )
                st.caption(f"Model: {R['model']}")
            report = build_report(R["model"], counts, parasites, rbc, pct, score, level, advice, prof)
            st.download_button("📄 Download report", report, file_name="smearscan_report.txt",
                               mime="text/plain", width="stretch")

        with st.expander("🔎 Everything the AI detected"):
            cd = R.get("cell_d")
            st.caption(
                (f"Estimated red-cell size: ~{cd:.0f} px · " if cd else "Estimated red-cell size: not measurable · ")
                + f"Image resized ×{R.get('scale', 1.0)} ({'auto' if R.get('scale_mode') == 'Auto' else 'manual'})"
            )
            allrows = {}
            for p in R["preds"]:
                k = (p["class"], p.get("model", "-"))
                allrows.setdefault(k, []).append(p["confidence"])
            if allrows:
                st.dataframe(
                    [{"Class": c, "Model": m, "Count": len(v), "Avg. confidence": round(sum(v) / len(v), 2)}
                     for (c, m), v in sorted(allrows.items(), key=lambda x: -len(x[1]))],
                    hide_index=True, width="stretch",
                )
            else:
                st.write("The AI detected nothing in this image.")

        with st.expander("📖 How to read the result"):
            st.markdown(
                "- **Malaria-like features** are spots the AI thinks may be *Plasmodium* parasites at various stages. They are not a confirmed result.\n"
                "- **Estimated parasitemia** is based only on what the AI counted in this one image and may differ from the whole slide.\n"
                "- **Risk score** combines the image result with patient information to help decide how soon to get a confirmatory test.\n"
                "- If red boxes appear where there is clearly no parasite, try raising the **minimum confidence** in Advanced settings."
            )

        st.warning("⚠️ This is a preliminary screening only, not a diagnosis. Results must be confirmed by medical professionals.")

# ================= Tab: About Malaria =================
with tab_learn:
    st.markdown("<div class='section-title'>What is malaria?</div>", unsafe_allow_html=True)
    st.markdown(
        "Malaria is an infection caused by ***Plasmodium*** parasites, spread to people by **female Anopheles mosquitoes**. "
        "The parasites first grow in the liver, then invade red blood cells, making them burst and causing cycles of fever. "
        "In Thailand, it is most common in forested and border areas."
    )
    k1, k2, k3 = st.columns(3, gap="medium")
    k1.markdown(card("🤒", "Common symptoms",
                     "High fever, chills, heavy sweating, headache, body aches, nausea, and fatigue. "
                     "Symptoms usually start about 1–4 weeks after a mosquito bite."), unsafe_allow_html=True)
    k2.markdown(card("🦟", "Prevention",
                     "Sleep under a mosquito net, use repellent, and wear long sleeves and trousers, "
                     "especially from dusk to dawn in forests or risk areas."), unsafe_allow_html=True)
    k3.markdown(card("🏥", "If you suspect malaria",
                     "Go to a health facility for a blood test and tell the doctor where you have been. "
                     "Malaria is curable when treated early with the right medicine."), unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>Parasites this system detects</div>", unsafe_allow_html=True)
    p1, p2 = st.columns(2, gap="medium")
    p1.markdown(card("🔵", "Plasmodium vivax",
                     "Common in Thailand. Infected red blood cells are often enlarged. "
                     "It can stay dormant in the liver (hypnozoites) and cause relapses."), unsafe_allow_html=True)
    p2.markdown(card("🔴", "Plasmodium falciparum",
                     "The species most likely to cause severe malaria. "
                     "Blood smears often show many small ring forms."), unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>Parasite stages inside red blood cells</div>", unsafe_allow_html=True)
    st.dataframe(
        [
            {"Stage": "Ring", "Appearance on smear": "Thin ring with 1–2 dark purple chromatin dots"},
            {"Stage": "Trophozoite", "Appearance on smear": "Larger, irregular shape; pigment starts to appear"},
            {"Stage": "Schizont", "Appearance on smear": "Divided into many nuclei (merozoites), ready to burst"},
            {"Stage": "Gametocyte", "Appearance on smear": "Sexual stage; mosquitoes pick up the parasite from this stage"},
        ],
        hide_index=True, width="stretch",
    )
    st.markdown(
        "<div class='warn-red' style='margin-top:14px'><b>🚨 Danger signs — go to a hospital immediately:</b> "
        "drowsiness, confusion, seizures, fast or difficult breathing, dark or very little urine, "
        "yellow skin or eyes, severe paleness</div>",
        unsafe_allow_html=True,
    )
    st.caption("For educational purposes only, not medical advice · In Thailand, call the Department of Disease Control hotline 1422")

# ================= Tab: How It Works =================
with tab_how:
    st.markdown("<div class='section-title'>Workflow</div>", unsafe_allow_html=True)
    steps = [
        ("📤", "Upload", "Receive a thin blood smear image from the user"),
        ("✂️", "Tiling", "Split the image into 640×640 px tiles so the AI sees cells more clearly"),
        ("🧠", "AI detection", "An object detection model finds red blood cells and malaria-like features, including stage"),
        ("🧮", "Risk scoring", "Estimate parasitemia, then combine it with patient information into a 0–100 score"),
    ]
    cols = st.columns(4, gap="medium")
    for i, (col, (ic, t, d)) in enumerate(zip(cols, steps), start=1):
        col.markdown(
            f"<div class='card'><div class='step-num'>{i}</div><div style='font-size:1.6rem;margin-top:8px'>{ic}</div>"
            f"<h4>{t}</h4><p>{d}</p></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("<div class='section-title'>Risk score formula</div>", unsafe_allow_html=True)
    st.markdown(
        "An **additive score** is used so it is easy to read and explain where the score comes from.\n\n"
        "| Factor | Points |\n|---|---|\n"
        "| Estimated parasitemia × 15 | max 100 |\n"
        "| Fever / chills in the past 2 weeks | +12 |\n"
        "| Lives in / travelled to a forest or border area | +12 |\n"
        "| Under 5 years old | +8 |\n"
        "| Pregnant | +8 |\n\n"
        "**Levels:** 0–29 Low · 30–59 Moderate · 60–100 High"
    )

    st.write("")
    st.markdown("<div class='section-title'>AI model comparison</div>", unsafe_allow_html=True)
    st.dataframe(
        [
            {"Model": n, "Training images": m["images"], "mAP@50 (%)": m["map"],
             "Precision (%)": m["precision"], "Recall (%)": m["recall"]}
            for n, m in MODELS.items()
        ],
        hide_index=True, width="stretch",
    )
    st.caption(
        "Precision = of the boxes the AI marks as parasites, how many are correct · "
        "Recall = of all real parasites, how many the AI finds · Figures from the model pages on Roboflow Universe"
    )

    st.write("")
    st.markdown("<div class='section-title'>Limitations</div>", unsafe_allow_html=True)
    st.markdown(
        "- Model accuracy is still moderate, so **every result must be confirmed by trained staff**\n"
        "- Results depend on image quality, staining, and magnification\n"
        "- Only one image is analyzed at a time, so parasitemia is an estimate for the captured area only\n"
        "- Not yet tested on real patient samples from Thailand; more data and testing are needed before clinical use"
    )

# ================= Tab: About the Project =================
with tab_about:
    st.markdown("<div class='section-title'>Background</div>", unsafe_allow_html=True)
    st.markdown(
        "SmearScan builds on **PawSmear**, a system that screens canine blood smears for *Ehrlichia canis*. "
        "It reuses the same pipeline (tiling → AI detection → risk scoring), extends it to **human disease**, "
        "and adds the ability to choose and compare more than one AI model."
    )
    b1, b2, b3 = st.columns(3, gap="medium")
    b1.markdown(card("🎯", "Goal",
                     "Speed up preliminary screening in places without enough experts to read slides."), unsafe_allow_html=True)
    b2.markdown(card("👥", "Users", "Public health workers, small laboratories, and microbiology students."),
                unsafe_allow_html=True)
    b3.markdown(card("🚀", "Next steps",
                     "Train on real images from Thai laboratories, add more parasite species, and support smartphone microscopes."),
                unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>Tools</div>", unsafe_allow_html=True)
    st.markdown("Python · Streamlit · Roboflow (Object Detection API) · Pillow · GitHub · Streamlit Community Cloud")

    st.markdown("<div class='section-title'>Model credits</div>", unsafe_allow_html=True)
    st.markdown(
        "Models from Roboflow Universe, used under the **CC BY 4.0** license\n"
        "- *malaria_broadinstitute_relabeled_to_poly_v2* — by **cells**\n"
        "- *Malaria – Final Yata* — by **robo-dataset**"
    )

    st.markdown("<div class='section-title'>FAQ</div>", unsafe_allow_html=True)
    with st.expander("Can this replace a doctor's examination?"):
        st.write("No. This is a preliminary screening tool. Every result must be confirmed by medical professionals.")
    with st.expander("Are uploaded images stored?"):
        st.write("The app does not save images or patient information, but images are sent to Roboflow for processing during analysis.")
    with st.expander("Why do the two models give different results?"):
        st.write("Each model was trained on a different image set, so they have different strengths. Comparing them helps show which result is more reliable.")

# ================= Footer =================
st.markdown(
    "<div class='footer'>🔬 SmearScan · Educational innovation project · "
    "Preliminary screening only, not a medical diagnosis</div>",
    unsafe_allow_html=True,
)
