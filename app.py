"""
SmearScan — เว็บคัดกรองเชื้อมาลาเรียเบื้องต้นจากภาพสเมียร์เลือด
ต่อยอดจาก pipeline ของ PawSmear: tiling -> Roboflow API -> นับ -> risk score
"""
import io
import random

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ---------------- ตั้งค่า ----------------
MODELS = {
    "Broad (P. vivax)": "malaria_broadinstitute_relabeled_to_poly_v2/2",
    "Yata (P. falciparum + P. vivax)": "malaria-final-yata-ptnoo/3",
}
NON_PARASITE = {"red blood cell", "leukocyte", "difficult"}
TILE = 640

FACTS = [
    "มาลาเรียติดต่อผ่านยุงก้นปล่องเพศเมียที่มีเชื้อ Plasmodium",
    "ในไทย มาลาเรียยังพบได้ตามพื้นที่ป่าและแนวชายแดน",
    "P. vivax หลบอยู่ในตับได้นาน ทำให้กลับมาป่วยซ้ำได้หลายเดือนต่อมา",
    "การตรวจสเมียร์เลือดด้วยกล้องจุลทรรศน์ยังเป็นวิธีมาตรฐานที่ใช้กันทั่วโลก",
    "อาการเด่นคือไข้หนาวสั่นเป็นพักๆ ปวดหัว และอ่อนเพลีย",
]

st.set_page_config(page_title="SmearScan", page_icon="🔬", layout="wide")


# ---------------- ฟังก์ชันหลัก ----------------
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
        return "สูง", "#d64545", "ควรพบแพทย์โดยเร็วเพื่อตรวจยืนยัน (เช่น ตรวจสเมียร์ซ้ำโดยเจ้าหน้าที่ หรือชุดตรวจเร็ว RDT)"
    if score >= 30:
        return "ปานกลาง", "#e0a030", "ควรปรึกษาแพทย์หรือสถานพยาบาลใกล้บ้านเพื่อตรวจเพิ่มเติม"
    return "ต่ำ", "#3a9d5d", "ยังไม่พบลักษณะที่น่ากังวล ถ้ามีไข้ต่อเนื่องควรไปพบแพทย์"


def draw_boxes(img, preds):
    out = img.copy()
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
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


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ ตั้งค่า")
    if not secret_key():
        st.text_input("Roboflow API key", type="password", key="api_key",
                      help="วางแล้วกด Enter")
        if get_api_key():
            st.success("ใส่ API key แล้ว ✓")
    model_name = st.selectbox("โมเดล", list(MODELS.keys()))
    with st.expander("ขั้นสูง"):
        confidence = st.slider("ความมั่นใจขั้นต่ำ (%)", 10, 90, 40, 5)
        overlap = st.slider("Overlap (%)", 10, 80, 30, 5)
    st.divider()
    st.subheader("💡 รู้หรือไม่?")
    st.info(random.choice(FACTS))

# ---------------- หน้าหลัก ----------------
st.title("🔬 SmearScan")
st.caption("ระบบช่วยคัดกรองลักษณะคล้ายเชื้อมาลาเรียจากภาพสเมียร์เลือดบาง (thin blood smear) ด้วย AI")

tab_scan, tab_about = st.tabs(["ตรวจภาพ", "เกี่ยวกับระบบ"])

with tab_scan:
    col_in, col_profile = st.columns([3, 2])
    with col_in:
        st.subheader("1. อัปโหลดภาพสเมียร์")
        file = st.file_uploader("รองรับ JPG / PNG", type=["jpg", "jpeg", "png"])
    with col_profile:
        st.subheader("2. ข้อมูลผู้ป่วย")
        age = st.number_input("อายุ (ปี)", 0, 120, 25)
        sex = st.radio("เพศ", ["ชาย", "หญิง"], horizontal=True)
        fever = st.checkbox("มีไข้ / หนาวสั่น ภายใน 2 สัปดาห์")
        travel = st.checkbox("เพิ่งเดินทางไป / อาศัยในพื้นที่ป่าหรือแนวชายแดน")
        pregnant = st.checkbox("ตั้งครรภ์") if sex == "หญิง" else False

    if file and st.button("🔍 วิเคราะห์", type="primary", use_container_width=True):
        key = get_api_key()
        if not key:
            st.error("กรุณาใส่ Roboflow API key ที่แถบด้านซ้ายก่อน")
            st.stop()
        img = Image.open(file).convert("RGB")
        bar = st.progress(0.0, text="กำลังเริ่ม...")
        try:
            preds = infer_tiled(MODELS[model_name], img, key, confidence, overlap, bar)
        except requests.HTTPError as e:
            bar.empty()
            st.error(f"เรียกโมเดลไม่สำเร็จ ({e.response.status_code}) — ตรวจ API key หรือชื่อโมเดลอีกครั้ง")
            st.stop()
        except requests.RequestException:
            bar.empty()
            st.error("เชื่อมต่อ Roboflow ไม่ได้ — ตรวจอินเทอร์เน็ตแล้วลองใหม่")
            st.stop()
        bar.empty()
        st.session_state["result"] = (img, preds, model_name, age, fever, travel, pregnant)

    if "result" in st.session_state:
        img, preds, used_model, age, fever, travel, pregnant = st.session_state["result"]
        counts, parasites, rbc, pct = summarize(preds)
        score, ai_part, extra = risk_score(pct, fever, travel, age < 5, pregnant)
        level, color, advice = risk_level(score)

        st.divider()
        st.subheader("3. ผลการคัดกรองเบื้องต้น")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ลักษณะคล้ายเชื้อที่พบ", parasites)
        m2.metric("เม็ดเลือดแดงที่นับได้", rbc)
        m3.metric("% ติดเชื้อ (ประมาณ)", f"{pct:.1f}%")
        m4.metric("คะแนนความเสี่ยง", f"{score}/100")

        st.markdown(
            f"<div style='padding:14px;border-radius:10px;background:{color}22;border-left:6px solid {color}'>"
            f"<b style='color:{color};font-size:1.2em'>ความเสี่ยง{level}</b><br>{advice}</div>",
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns([3, 2])
        with c1:
            st.image(draw_boxes(img, preds), caption="กรอบแดง = ลักษณะคล้ายเชื้อ | กรอบเขียว = เม็ดเลือด", use_container_width=True)
        with c2:
            st.markdown("**แยกตามชนิด / ระยะ**")
            rows = [{"ชนิด": c, "จำนวน": n} for c, n in sorted(counts.items(), key=lambda x: -x[1]) if is_parasite(c)]
            if rows:
                st.dataframe(rows, hide_index=True, use_container_width=True)
            else:
                st.write("ไม่พบลักษณะคล้ายเชื้อ")
            st.markdown("**ที่มาของคะแนน**")
            st.write(f"- จากภาพ (% × 15, สูงสุด 100): **{ai_part}**")
            st.write(f"- จากข้อมูลผู้ป่วย: **+{extra}**")
            st.caption(f"โมเดลที่ใช้: {used_model}")

        st.warning("ผลนี้เป็นการคัดกรองเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัย ต้องยืนยันผลโดยบุคลากรทางการแพทย์")

with tab_about:
    st.markdown(
        """
### ระบบทำงานยังไง
1. **ตัดภาพเป็นส่วนย่อย (tiling)** ขนาด 640×640 ให้โมเดลเห็นเซลล์ชัดขึ้น
2. **ตรวจจับด้วย AI** ผ่าน Roboflow object detection หาเม็ดเลือดแดงและลักษณะคล้ายเชื้อ *Plasmodium*
3. **คำนวณ % ติดเชื้อโดยประมาณ** = ลักษณะคล้ายเชื้อ ÷ (ลักษณะคล้ายเชื้อ + เม็ดเลือดแดง)
4. **ให้คะแนนความเสี่ยง** แบบบวกคะแนน (อ่านง่าย อธิบายได้) จากผลภาพ + ไข้ (+12) + ประวัติเดินทาง (+12) + อายุต่ำกว่า 5 ปี (+8) + ตั้งครรภ์ (+8)

### พัฒนาต่อจาก PawSmear
ใช้ pipeline เดียวกับ PawSmear (ระบบคัดกรอง *Ehrlichia canis* ในสุนัข) แล้วขยายไปที่เชื้อมาลาเรียในคน
พร้อมเปรียบเทียบโมเดลได้มากกว่า 1 ตัว

### เครดิตโมเดล (CC BY 4.0, Roboflow Universe)
- *malaria_broadinstitute_relabeled_to_poly_v2* — by cells
- *Malaria – Final Yata* — by robo-dataset
"""
    )
