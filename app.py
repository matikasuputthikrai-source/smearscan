"""
SmearScan — เว็บคัดกรองลักษณะคล้ายเชื้อมาลาเรียเบื้องต้นจากภาพสเมียร์เลือด
ต่อยอดจาก pipeline ของ PawSmear: tiling -> Roboflow API -> นับ -> risk score
"""
import datetime
import io
import random

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ================= ข้อมูลคงที่ =================
MODELS = {
    "Broad (P. vivax)": {
        "id": "malaria_broadinstitute_relabeled_to_poly_v2/2",
        "desc": "เน้น P. vivax แยกระยะ trophozoite / schizont / gametocyte",
        "map": 63.1, "precision": 53.3, "recall": 69.5, "images": "1,328",
        "author": "cells",
    },
    "Yata (P. falciparum + P. vivax)": {
        "id": "malaria-final-yata-ptnoo/3",
        "desc": "ครอบคลุมทั้ง P. falciparum และ P. vivax หลายระยะ",
        "map": 56.3, "precision": 57.4, "recall": 59.9, "images": "4,779",
        "author": "robo-dataset",
    },
}
NON_PARASITE = {"red blood cell", "leukocyte", "difficult"}
TILE = 640

FACTS = [
    "มาลาเรียติดต่อผ่านยุงก้นปล่องเพศเมียที่มีเชื้อ Plasmodium",
    "ในไทย มาลาเรียยังพบได้ตามพื้นที่ป่าและแนวชายแดน",
    "P. vivax หลบอยู่ในตับได้นาน ทำให้กลับมาป่วยซ้ำได้หลายเดือนต่อมา",
    "การตรวจสเมียร์เลือดด้วยกล้องจุลทรรศน์ยังเป็นวิธีมาตรฐานที่ใช้กันทั่วโลก",
    "อาการเด่นคือไข้หนาวสั่นเป็นพักๆ ปวดหัว และอ่อนเพลีย",
    "ยุงก้นปล่องมักออกหากินช่วงพลบค่ำถึงรุ่งเช้า",
]

st.set_page_config(page_title="SmearScan · คัดกรองมาลาเรียด้วย AI", page_icon="🔬", layout="wide")

# ================= สไตล์ =================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Prompt:wght@400;500;600;700&family=Sarabun:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input, button, textarea {
    font-family: 'Sarabun', sans-serif;
}
h1, h2, h3, h4 { font-family: 'Prompt', sans-serif !important; }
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
    display: flex; align-items: center; justify-content: center; font-weight: 700; font-family: 'Prompt';
}
.section-title { font-family: 'Prompt'; font-size: 1.45rem; font-weight: 600; color: #7b1e3a; margin: 8px 0 12px 0; }

.result-box { border-radius: 16px; padding: 18px 22px; margin: 6px 0 14px 0; }
.result-box .lvl { font-family: 'Prompt'; font-size: 1.5rem; font-weight: 700; }

.stat {
    background: #fff; border: 1px solid #f0dde3; border-radius: 14px; padding: 14px 16px; text-align: center;
}
.stat .v { font-family: 'Prompt'; font-size: 1.9rem; font-weight: 700; color: #7b1e3a; line-height: 1.2; }
.stat .l { font-size: .9rem; color: #666; }

.warn-red { background: #fdecec; border-left: 6px solid #d64545; border-radius: 12px; padding: 14px 18px; }
.footer { text-align: center; color: #888; font-size: .85rem; margin-top: 36px; padding: 18px 0; border-top: 1px solid #eee; }

[data-testid="stSidebar"] { background: #fbf4f6; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #fbf0f3; border-radius: 10px 10px 0 0; padding: 8px 18px; font-family: 'Prompt';
}
.stTabs [aria-selected="true"] { background: #b23a5b !important; color: #fff !important; }
div.stButton > button[kind="primary"], div.stDownloadButton > button {
    border-radius: 12px; font-family: 'Prompt'; font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ================= ฟังก์ชันหลัก =================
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
            progress.progress((i + 1) / len(tiles), text=f"กำลังวิเคราะห์ส่วนที่ {i + 1}/{len(tiles)}")
    return preds


def is_parasite(cls):
    return cls.strip().lower() not in NON_PARASITE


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
        return "สูง", "#d64545", "#fdecec", "ควรพบแพทย์โดยเร็วเพื่อตรวจยืนยัน เช่น ตรวจสเมียร์ซ้ำโดยเจ้าหน้าที่ หรือชุดตรวจเร็ว (RDT)"
    if score >= 30:
        return "ปานกลาง", "#d98a1c", "#fdf4e6", "ควรปรึกษาแพทย์หรือสถานพยาบาลใกล้บ้านเพื่อตรวจเพิ่มเติม"
    return "ต่ำ", "#2f8f57", "#eaf6ee", "ยังไม่พบลักษณะที่น่ากังวล ถ้ายังมีไข้ต่อเนื่องควรไปพบแพทย์"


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
    lines = [
        "SmearScan - รายงานผลคัดกรองเบื้องต้น",
        f"วันที่: {now}",
        f"โมเดล: {model_name} ({MODELS[model_name]['id']})",
        "",
        "ข้อมูลผู้ป่วย",
        f"- อายุ: {profile['age']} ปี | เพศ: {profile['sex']}",
        f"- มีไข้/หนาวสั่น: {'ใช่' if profile['fever'] else 'ไม่'}",
        f"- อยู่/เดินทางในพื้นที่เสี่ยง: {'ใช่' if profile['travel'] else 'ไม่'}",
        f"- ตั้งครรภ์: {'ใช่' if profile['pregnant'] else 'ไม่'}",
        "",
        "ผลจากภาพ",
        f"- ลักษณะคล้ายเชื้อ: {parasites}",
        f"- เม็ดเลือดแดงที่นับได้: {rbc}",
        f"- % ติดเชื้อโดยประมาณ: {pct:.1f}%",
    ]
    for c, n in sorted(counts.items(), key=lambda x: -x[1]):
        if is_parasite(c):
            lines.append(f"  · {c}: {n}")
    lines += [
        "",
        f"คะแนนความเสี่ยง: {score}/100 (ระดับ{level})",
        f"คำแนะนำ: {advice}",
        "",
        "หมายเหตุ: ผลนี้เป็นการคัดกรองเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัย ต้องยืนยันผลโดยบุคลากรทางการแพทย์",
    ]
    return "\n".join(lines)


def card(icon, title, body):
    return f"<div class='card'><div style='font-size:1.8rem'>{icon}</div><h4>{title}</h4><p>{body}</p></div>"


# ================= Sidebar =================
with st.sidebar:
    st.markdown("## 🔬 SmearScan")
    st.caption("ระบบช่วยคัดกรองมาลาเรียเบื้องต้นด้วย AI")
    st.divider()
    st.markdown("### ⚙️ ตั้งค่า")
    if not secret_key():
        st.text_input("Roboflow API key", type="password", key="api_key", help="วางแล้วกด Enter")
        if get_api_key():
            st.success("ใส่ API key แล้ว ✓")
    model_name = st.selectbox("เลือกโมเดล AI", list(MODELS.keys()))
    st.caption(MODELS[model_name]["desc"])
    with st.expander("ตั้งค่าขั้นสูง"):
        confidence = st.slider("ความมั่นใจขั้นต่ำ (%)", 10, 90, 40, 5,
                               help="ค่าสูง = กรอบน้อยลงแต่แม่นขึ้น | ค่าต่ำ = จับได้มากขึ้นแต่อาจผิดมากขึ้น")
        overlap = st.slider("Overlap (%)", 10, 80, 30, 5, help="ใช้ตัดกรอบที่ซ้อนกัน")
    st.divider()
    st.markdown("### 💡 รู้หรือไม่?")
    st.info(random.choice(FACTS))
    st.divider()
    st.markdown(
        "<div class='warn-red'><b>🚨 อาการรุนแรง ไปโรงพยาบาลทันที</b><br>"
        "ซึม สับสน ชัก หายใจลำบาก ปัสสาวะสีเข้ม ตัวเหลืองตาเหลือง</div>",
        unsafe_allow_html=True,
    )

# ================= Hero =================
st.markdown(
    """
<div class="hero">
  <h1>🔬 SmearScan</h1>
  <p>ระบบช่วยคัดกรองลักษณะคล้ายเชื้อมาลาเรียจากภาพสเมียร์เลือดบาง (thin blood smear) ด้วย AI
  อัปโหลดภาพ กรอกข้อมูลผู้ป่วย แล้วรับผลคัดกรองเบื้องต้นภายในไม่กี่วินาที</p>
  <span class="pill">🧠 Object Detection</span>
  <span class="pill">🩸 Plasmodium vivax / falciparum</span>
  <span class="pill">⚡ ผลภายในไม่กี่วินาที</span>
</div>
""",
    unsafe_allow_html=True,
)

tab_scan, tab_learn, tab_how, tab_about = st.tabs(
    ["🩺 ตรวจภาพ", "📚 ความรู้เรื่องมาลาเรีย", "⚙️ ระบบทำงานยังไง", "ℹ️ เกี่ยวกับโครงการ"]
)

# ================= Tab: ตรวจภาพ =================
with tab_scan:
    col_in, col_profile = st.columns([3, 2], gap="large")
    with col_in:
        st.markdown("<div class='section-title'>① อัปโหลดภาพสเมียร์เลือด</div>", unsafe_allow_html=True)
        file = st.file_uploader("รองรับ JPG / PNG — ใช้ภาพสเมียร์บางที่ย้อม Giemsa และเห็นเม็ดเลือดชัด",
                                type=["jpg", "jpeg", "png"])
        if file:
            st.image(file, caption="ภาพที่อัปโหลด", width="stretch")
        else:
            with st.expander("📷 เคล็ดลับถ่ายภาพให้ได้ผลดี"):
                st.markdown(
                    "- ใช้กำลังขยาย **100x (oil immersion)**\n"
                    "- ถ่ายบริเวณที่เม็ดเลือดเรียงตัว**ชั้นเดียว** ไม่ซ้อนกัน\n"
                    "- โฟกัสให้คม แสงสม่ำเสมอ ไม่มีเงา\n"
                    "- หลีกเลี่ยงภาพที่มีกรอบ ลายน้ำ หรือตัวหนังสือทับ"
                )
    with col_profile:
        st.markdown("<div class='section-title'>② ข้อมูลผู้ป่วย</div>", unsafe_allow_html=True)
        with st.container(border=True):
            a1, a2 = st.columns(2)
            age = a1.number_input("อายุ (ปี)", 0, 120, 25)
            sex = a2.radio("เพศ", ["ชาย", "หญิง"], horizontal=True)
            fever = st.checkbox("🌡️ มีไข้ / หนาวสั่น ภายใน 2 สัปดาห์")
            travel = st.checkbox("🌳 เพิ่งเดินทางไป / อาศัยในพื้นที่ป่าหรือแนวชายแดน")
            pregnant = st.checkbox("🤰 ตั้งครรภ์") if sex == "หญิง" else False
            st.caption("ข้อมูลนี้ใช้คำนวณคะแนนความเสี่ยงเท่านั้น ระบบไม่ได้บันทึกไว้")

    st.write("")
    analyze = st.button("🔍 วิเคราะห์ภาพ", type="primary", width="stretch", disabled=not file)

    if file and analyze:
        key = get_api_key()
        if not key:
            st.error("กรุณาใส่ Roboflow API key ที่แถบด้านซ้ายก่อน")
            st.stop()
        img = Image.open(file).convert("RGB")
        bar = st.progress(0.0, text="กำลังเริ่ม...")
        try:
            preds = infer_tiled(MODELS[model_name]["id"], img, key, confidence, overlap, bar)
        except requests.HTTPError as e:
            bar.empty()
            st.error(f"เรียกโมเดลไม่สำเร็จ ({e.response.status_code}) — ตรวจ API key หรือชื่อโมเดลอีกครั้ง")
            st.stop()
        except requests.RequestException:
            bar.empty()
            st.error("เชื่อมต่อ Roboflow ไม่ได้ — ตรวจอินเทอร์เน็ตแล้วลองใหม่")
            st.stop()
        bar.empty()
        st.session_state["result"] = {
            "img": img, "preds": preds, "model": model_name,
            "profile": {"age": age, "sex": sex, "fever": fever, "travel": travel, "pregnant": pregnant},
        }

    if "result" in st.session_state:
        R = st.session_state["result"]
        prof = R["profile"]
        counts, parasites, rbc, pct = summarize(R["preds"])
        score, ai_part, extra = risk_score(pct, prof["fever"], prof["travel"], prof["age"] < 5, prof["pregnant"])
        level, color, bg, advice = risk_level(score)

        st.divider()
        st.markdown("<div class='section-title'>③ ผลการคัดกรองเบื้องต้น</div>", unsafe_allow_html=True)

        st.markdown(
            f"<div class='result-box' style='background:{bg};border-left:8px solid {color}'>"
            f"<div class='lvl' style='color:{color}'>ความเสี่ยง{level} · {score}/100</div>"
            f"<div style='margin-top:4px'>{advice}</div></div>",
            unsafe_allow_html=True,
        )

        s1, s2, s3, s4 = st.columns(4)
        for col, v, l in [
            (s1, parasites, "ลักษณะคล้ายเชื้อที่พบ"),
            (s2, rbc, "เม็ดเลือดแดงที่นับได้"),
            (s3, f"{pct:.1f}%", "% ติดเชื้อ (ประมาณ)"),
            (s4, f"{score}", "คะแนนความเสี่ยง / 100"),
        ]:
            col.markdown(f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>",
                         unsafe_allow_html=True)
        st.write("")
        st.progress(score / 100)

        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            view = st.radio("มุมมองภาพ", ["ภาพที่ตีกรอบแล้ว", "ภาพต้นฉบับ"], horizontal=True, label_visibility="collapsed")
            shown = draw_boxes(R["img"], R["preds"]) if view == "ภาพที่ตีกรอบแล้ว" else R["img"]
            st.image(shown, caption="🟥 กรอบแดง = ลักษณะคล้ายเชื้อ  |  🟩 กรอบเขียว = เม็ดเลือด", width="stretch")
        with c2:
            with st.container(border=True):
                st.markdown("**🧫 แยกตามชนิด / ระยะ**")
                rows = [{"ชนิด / ระยะ": c, "จำนวน": n}
                        for c, n in sorted(counts.items(), key=lambda x: -x[1]) if is_parasite(c)]
                if rows:
                    st.dataframe(rows, hide_index=True, width="stretch")
                else:
                    st.write("ไม่พบลักษณะคล้ายเชื้อ")
            with st.container(border=True):
                st.markdown("**🧮 ที่มาของคะแนน**")
                st.markdown(
                    f"- จากภาพ (% × 15, สูงสุด 100): **{ai_part}**\n"
                    f"- มีไข้/หนาวสั่น: **+{12 if prof['fever'] else 0}**\n"
                    f"- พื้นที่เสี่ยง: **+{12 if prof['travel'] else 0}**\n"
                    f"- อายุต่ำกว่า 5 ปี: **+{8 if prof['age'] < 5 else 0}**\n"
                    f"- ตั้งครรภ์: **+{8 if prof['pregnant'] else 0}**"
                )
                st.caption(f"โมเดล: {R['model']}")
            report = build_report(R["model"], counts, parasites, rbc, pct, score, level, advice, prof)
            st.download_button("📄 ดาวน์โหลดรายงานผล", report, file_name="smearscan_report.txt",
                               mime="text/plain", width="stretch")

        with st.expander("📖 อ่านผลยังไง"):
            st.markdown(
                "- **ลักษณะคล้ายเชื้อ** คือจุดที่ AI คิดว่าน่าจะเป็นเชื้อ *Plasmodium* ในระยะต่างๆ ไม่ใช่ผลยืนยัน\n"
                "- **% ติดเชื้อโดยประมาณ** คำนวณจากจำนวนที่ AI นับได้ในภาพนี้ภาพเดียว อาจต่างจากค่าจริงของทั้งสไลด์\n"
                "- **คะแนนความเสี่ยง** รวมผลจากภาพกับข้อมูลผู้ป่วย เพื่อช่วยตัดสินใจว่าควรไปตรวจยืนยันเร็วแค่ไหน\n"
                "- ถ้าเห็นกรอบแดงในที่ที่ไม่น่าใช่เชื้อ ลองเพิ่ม **ความมั่นใจขั้นต่ำ** ในตั้งค่าขั้นสูง"
            )

        st.warning("⚠️ ผลนี้เป็นการคัดกรองเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัย ต้องยืนยันผลโดยบุคลากรทางการแพทย์")

# ================= Tab: ความรู้ =================
with tab_learn:
    st.markdown("<div class='section-title'>มาลาเรียคืออะไร</div>", unsafe_allow_html=True)
    st.markdown(
        "มาลาเรียเป็นโรคติดเชื้อปรสิตในสกุล ***Plasmodium*** ที่ติดต่อสู่คนผ่าน**ยุงก้นปล่องเพศเมีย** "
        "เชื้อจะเข้าไปเจริญในตับ แล้วออกมาบุกรุกเม็ดเลือดแดง ทำให้เม็ดเลือดแดงแตกและเกิดไข้เป็นรอบๆ "
        "ในไทยพบมากตามพื้นที่ป่าและแนวชายแดน"
    )
    k1, k2, k3 = st.columns(3, gap="medium")
    k1.markdown(card("🤒", "อาการที่พบบ่อย",
                     "ไข้สูง หนาวสั่น เหงื่อออกมาก ปวดหัว ปวดเมื่อยตัว คลื่นไส้ อ่อนเพลีย "
                     "มักเริ่มหลังถูกยุงกัดประมาณ 1–4 สัปดาห์"), unsafe_allow_html=True)
    k2.markdown(card("🦟", "การป้องกัน",
                     "นอนในมุ้ง ทายากันยุง ใส่เสื้อแขนยาวกางเกงขายาว "
                     "โดยเฉพาะช่วงพลบค่ำถึงเช้า เมื่อเข้าป่าหรือพื้นที่เสี่ยง"), unsafe_allow_html=True)
    k3.markdown(card("🏥", "ถ้าสงสัยว่าเป็น",
                     "ไปสถานพยาบาลเพื่อตรวจเลือด บอกแพทย์ว่าเคยไปพื้นที่ไหน "
                     "มาลาเรียรักษาหายได้ถ้าได้ยาเร็วและถูกชนิด"), unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>เชื้อที่ระบบนี้ตรวจจับ</div>", unsafe_allow_html=True)
    p1, p2 = st.columns(2, gap="medium")
    p1.markdown(card("🔵", "Plasmodium vivax",
                     "พบบ่อยในไทย เม็ดเลือดแดงที่ติดเชื้อมักขยายใหญ่ "
                     "เชื้อหลบในตับได้ (hypnozoite) จึงกลับมาป่วยซ้ำได้"), unsafe_allow_html=True)
    p2.markdown(card("🔴", "Plasmodium falciparum",
                     "ทำให้เกิดมาลาเรียชนิดรุนแรงได้มากที่สุด "
                     "ในเลือดมักเห็นเป็นวงแหวนเล็กๆ (ring form) จำนวนมาก"), unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>ระยะของเชื้อในเม็ดเลือดแดง</div>", unsafe_allow_html=True)
    st.dataframe(
        [
            {"ระยะ": "Ring (วงแหวน)", "ลักษณะในสเมียร์": "วงแหวนบางมีจุดโครมาตินสีม่วงเข้ม 1–2 จุด"},
            {"ระยะ": "Trophozoite", "ลักษณะในสเมียร์": "เชื้อโตขึ้น รูปร่างไม่แน่นอน เริ่มเห็นเม็ดสี"},
            {"ระยะ": "Schizont", "ลักษณะในสเมียร์": "แบ่งตัวเป็นหลายนิวเคลียส (merozoite) เตรียมแตกออก"},
            {"ระยะ": "Gametocyte", "ลักษณะในสเมียร์": "ระยะสืบพันธุ์ ยุงรับเชื้อจากระยะนี้ไปแพร่ต่อ"},
        ],
        hide_index=True, width="stretch",
    )
    st.markdown(
        "<div class='warn-red' style='margin-top:14px'><b>🚨 สัญญาณอันตราย ต้องไปโรงพยาบาลทันที:</b> "
        "ซึม สับสน ชัก หายใจหอบเหนื่อย ปัสสาวะสีเข้มหรือออกน้อย ตัวเหลืองตาเหลือง ซีดมาก</div>",
        unsafe_allow_html=True,
    )
    st.caption("ข้อมูลเพื่อการศึกษา ไม่ใช่คำแนะนำทางการแพทย์ · สอบถามเพิ่มเติม สายด่วนกรมควบคุมโรค 1422")

# ================= Tab: ระบบทำงานยังไง =================
with tab_how:
    st.markdown("<div class='section-title'>ขั้นตอนการทำงาน</div>", unsafe_allow_html=True)
    steps = [
        ("📤", "อัปโหลดภาพ", "รับภาพสเมียร์เลือดบางจากผู้ใช้"),
        ("✂️", "ตัดภาพ (Tiling)", "แบ่งภาพเป็นส่วนละ 640×640 พิกเซล ให้ AI เห็นเซลล์ชัดขึ้น"),
        ("🧠", "AI ตรวจจับ", "โมเดล Object Detection หาเม็ดเลือดแดงและลักษณะคล้ายเชื้อ พร้อมระบุระยะ"),
        ("🧮", "ประเมินความเสี่ยง", "คำนวณ % ติดเชื้อ แล้วรวมกับข้อมูลผู้ป่วยเป็นคะแนน 0–100"),
    ]
    cols = st.columns(4, gap="medium")
    for i, (col, (ic, t, d)) in enumerate(zip(cols, steps), start=1):
        col.markdown(
            f"<div class='card'><div class='step-num'>{i}</div><div style='font-size:1.6rem;margin-top:8px'>{ic}</div>"
            f"<h4>{t}</h4><p>{d}</p></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("<div class='section-title'>สูตรคะแนนความเสี่ยง</div>", unsafe_allow_html=True)
    st.markdown(
        "ใช้แบบ**บวกคะแนน** เพื่อให้อ่านง่ายและอธิบายได้ว่าคะแนนมาจากไหน\n\n"
        "| ปัจจัย | คะแนน |\n|---|---|\n"
        "| % ติดเชื้อจากภาพ × 15 | สูงสุด 100 |\n"
        "| มีไข้ / หนาวสั่นภายใน 2 สัปดาห์ | +12 |\n"
        "| อยู่ / เดินทางในพื้นที่ป่าหรือชายแดน | +12 |\n"
        "| อายุต่ำกว่า 5 ปี | +8 |\n"
        "| ตั้งครรภ์ | +8 |\n\n"
        "**ระดับ:** 0–29 ต่ำ · 30–59 ปานกลาง · 60–100 สูง"
    )

    st.write("")
    st.markdown("<div class='section-title'>เปรียบเทียบโมเดล AI</div>", unsafe_allow_html=True)
    st.dataframe(
        [
            {"โมเดล": n, "จำนวนภาพที่ใช้เทรน": m["images"], "mAP@50 (%)": m["map"],
             "Precision (%)": m["precision"], "Recall (%)": m["recall"]}
            for n, m in MODELS.items()
        ],
        hide_index=True, width="stretch",
    )
    st.caption(
        "Precision = ในกรอบที่ AI บอกว่าเป็นเชื้อ ถูกกี่ % · Recall = ในเชื้อทั้งหมดที่มีจริง AI หาเจอกี่ % · "
        "ตัวเลขจากหน้าโมเดลบน Roboflow Universe"
    )

    st.write("")
    st.markdown("<div class='section-title'>ข้อจำกัด</div>", unsafe_allow_html=True)
    st.markdown(
        "- ความแม่นยำของโมเดลยังอยู่ในระดับปานกลาง **ต้องมีบุคลากรตรวจยืนยันทุกครั้ง**\n"
        "- ผลขึ้นกับคุณภาพภาพ การย้อมสี และกำลังขยาย\n"
        "- วิเคราะห์ภาพทีละภาพ % ติดเชื้อจึงเป็นค่าประมาณจากบริเวณที่ถ่ายเท่านั้น\n"
        "- ยังไม่ได้ทดสอบกับตัวอย่างจากผู้ป่วยจริงในไทย ต้องเก็บข้อมูลและทดสอบเพิ่มก่อนใช้ทางคลินิก"
    )

# ================= Tab: เกี่ยวกับ =================
with tab_about:
    st.markdown("<div class='section-title'>ที่มาของโครงการ</div>", unsafe_allow_html=True)
    st.markdown(
        "SmearScan พัฒนาต่อยอดจาก **PawSmear** ระบบคัดกรองเชื้อ *Ehrlichia canis* จากภาพสเมียร์เลือดสุนัข "
        "โดยนำ pipeline เดิม (tiling → AI ตรวจจับ → ให้คะแนนความเสี่ยง) มาขยายไปสู่**โรคในคน** "
        "และเพิ่มความสามารถในการเลือกและเปรียบเทียบโมเดล AI ได้มากกว่า 1 ตัว"
    )
    b1, b2, b3 = st.columns(3, gap="medium")
    b1.markdown(card("🎯", "เป้าหมาย",
                     "ช่วยคัดกรองเบื้องต้นให้เร็วขึ้น ในพื้นที่ที่ผู้เชี่ยวชาญอ่านสไลด์มีไม่พอ"), unsafe_allow_html=True)
    b2.markdown(card("👥", "ผู้ใช้", "เจ้าหน้าที่สาธารณสุข ห้องแล็บขนาดเล็ก และผู้เรียนด้านจุลชีววิทยา"),
                unsafe_allow_html=True)
    b3.markdown(card("🚀", "แผนต่อไป",
                     "เก็บภาพจริงจากห้องแล็บในไทยมาเทรนเพิ่ม เพิ่มชนิดเชื้อ และรองรับกล้องมือถือ"),
                unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='section-title'>เครื่องมือที่ใช้</div>", unsafe_allow_html=True)
    st.markdown("Python · Streamlit · Roboflow (Object Detection API) · Pillow · GitHub · Streamlit Community Cloud")

    st.markdown("<div class='section-title'>เครดิตโมเดล</div>", unsafe_allow_html=True)
    st.markdown(
        "โมเดลจาก Roboflow Universe ใช้ภายใต้สัญญาอนุญาต **CC BY 4.0**\n"
        "- *malaria_broadinstitute_relabeled_to_poly_v2* — by **cells**\n"
        "- *Malaria – Final Yata* — by **robo-dataset**"
    )

    st.markdown("<div class='section-title'>คำถามที่พบบ่อย</div>", unsafe_allow_html=True)
    with st.expander("ใช้แทนการตรวจของแพทย์ได้ไหม?"):
        st.write("ไม่ได้ ระบบนี้เป็นเครื่องมือช่วยคัดกรองเบื้องต้น ผลทุกครั้งต้องยืนยันโดยบุคลากรทางการแพทย์")
    with st.expander("ภาพที่อัปโหลดถูกเก็บไว้ไหม?"):
        st.write("ระบบไม่ได้บันทึกภาพหรือข้อมูลผู้ป่วยไว้ แต่ภาพจะถูกส่งไปประมวลผลที่ Roboflow ระหว่างวิเคราะห์")
    with st.expander("ทำไมผลของ 2 โมเดลไม่เหมือนกัน?"):
        st.write("แต่ละโมเดลเทรนจากชุดภาพต่างกัน จึงเก่งคนละแบบ การเลือกเทียบกันช่วยให้เห็นว่าผลไหนน่าเชื่อถือกว่า")

# ================= Footer =================
st.markdown(
    "<div class='footer'>🔬 SmearScan · โครงการนวัตกรรมเพื่อการศึกษา · "
    "ผลเป็นการคัดกรองเบื้องต้น ไม่ใช่การวินิจฉัยทางการแพทย์</div>",
    unsafe_allow_html=True,
)
