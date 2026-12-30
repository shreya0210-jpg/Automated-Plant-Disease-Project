import sys; sys.path.insert(0, "src")
import time, numpy as np, streamlit as st, matplotlib
from PIL import Image, ImageOps
from common import load, gradcam, EVAL_TF
from recommendations import advise

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
get_model = st.cache_resource(lambda: load("models/efficientnet_b0_plant.pt"))
st.title("🌿 Plant Disease Detector")
st.caption("Upload or photograph one leaf against a plain background. Covers 14 crops in the PlantVillage dataset.")
up = st.file_uploader("Leaf image", type=["jpg","jpeg","png"])
if st.toggle("Use camera"): up = st.camera_input("Take a photo") or up
if up:
    try: img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
    except Exception: st.error("Could not read that image."); st.stop()
    m, classes = get_model(); t = time.perf_counter()
    probs, cam = gradcam(m, EVAL_TF(img)[None]); ms = 1000*(time.perf_counter()-t)
    pretty = lambda c: c.replace("___"," - ").replace("_"," ")
    top = probs.topk(3); label = classes[int(top.indices[0])]; conf = float(top.values[0])
    small = np.asarray(img.resize((224,224)))/255
    heat = matplotlib.colormaps["jet"](cam)[...,:3]
    a,b = st.columns(2); a.image(img, caption="Your leaf"); b.image(0.6*small+0.4*heat, caption="Where the model looked (Grad-CAM)")
    if conf < 0.6:
        st.warning(f"Not sure (best guess: {pretty(label)}, {conf:.0%}). Retake the photo, or ask an agriculture expert.")
    else:
        st.subheader(f"Detected: {pretty(label)}"); st.metric("Confidence", f"{conf:.1%}"); st.info(advise(label))
    st.write("Top 3"); 
    for v,i in zip(top.values, top.indices): st.progress(float(v), text=f"{pretty(classes[int(i)])}: {float(v):.1%}")
    st.caption(f"Prediction time {ms:.0f} ms. Advice is general; follow local expert guidance and product labels.")
