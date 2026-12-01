from __future__ import annotations

from io import BytesIO
from pathlib import Path
import os
import zipfile
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from components.charts import show_distributions
from components.image_viewer import segmentation_overlay
from services.classical_segmentation import segment_cells
from services.image_loader import ImageValidationError, load_image
from services.morphology import measure_objects, summary_statistics
from services.preprocessing import preprocess
from services.report_generator import build_report
from services.validation import (MAX_ZIP_BYTES, ValidationInputError,
                                 comparison_overlay, load_binary_mask,
                                 load_instance_masks_zip, validate_masks)


def cv_error():
    """Return OpenCV's exception class when available."""
    try:
        import cv2
        return cv2.error
    except ImportError:
        return RuntimeError


st.set_page_config(page_title="BioVision AI", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"] {background:#0D0D0D;color:#F5F5F5}
[data-testid="stSidebar"] {background:#171717;border-right:1px solid #333333}
[data-testid="stMainBlockContainer"] {max-width:1280px;padding-top:1.4rem;padding-bottom:3rem}
.hero {padding:1rem 0 1.15rem;margin-bottom:1rem;border-bottom:1px solid #333333;color:#F5F5F5}
.hero h1 {color:#F5F5F5;font-size:2.2rem;margin:0 0 .2rem}
.hero p {color:#B8B8B8;margin:0;font-size:1rem}
h1,h2,h3,h4 {color:#F5F5F5;letter-spacing:.01em}
.stApp p,.stApp li,.stApp label,[data-testid="stWidgetLabel"],[data-testid="stMarkdownContainer"] {color:#F0F0F0}
[data-testid="stCaptionContainer"],.stCaption {color:#B8B8B8;font-size:.9rem}
[data-testid="stExpander"] {background:#171717;border:1px solid #333333;border-radius:8px}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p {color:#F5F5F5}
[data-testid="stMetric"] {background:#1F1F1F;border:1px solid #333333;border-radius:8px;padding:.75rem}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"] {color:#F5F5F5}
[data-testid="stMetricDelta"] {color:#B8B8B8}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color:#E7E7E7}
[data-testid="stSidebar"] a,[data-testid="stSidebar"] a:visited,.stApp a,.stApp a:visited {color:#8AB4F8}
[data-testid="stSidebar"] a:hover,.stApp a:hover {color:#B7D1FF}
[data-baseweb="input"] input,[data-baseweb="textarea"] textarea,[data-baseweb="select"] > div {background:#1F1F1F;color:#F5F5F5;border-color:#444}
[data-baseweb="select"] * {color:#F5F5F5}
[role="listbox"],[role="option"],[data-baseweb="popover"] {background:#1F1F1F;color:#F5F5F5}
[role="option"]:hover {background:#333333}
[data-testid="stFileUploaderDropzone"] {background:#1F1F1F;border:1px dashed #555;color:#F5F5F5}
[data-testid="stFileUploader"] p,[data-testid="stFileUploader"] small {color:#D0D0D0}
[data-testid="stFileUploader"] button {background:#292929;color:#F5F5F5;border:1px solid #555}
div.stButton > button[kind="primary"],div.stDownloadButton > button {background:#8AB4F8;border:1px solid #8AB4F8;color:#101820;font-weight:600;border-radius:6px}
div.stButton > button[kind="primary"]:hover,div.stDownloadButton > button:hover {background:#B7D1FF;border-color:#B7D1FF;color:#101820}
div.stButton > button:not([kind="primary"]) {background:#1F1F1F;color:#F5F5F5;border:1px solid #444}
[data-testid="stAlert"] {background:#1F1F1F;color:#F5F5F5;border:1px solid #444}
[data-testid="stAlert"] p,[data-testid="stAlert"] div {color:#F5F5F5}
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid #333;background:#1F1F1F}
[data-testid="stProgressBar"] > div > div {background:#8AB4F8}
hr {border-color:#333333}
.section-anchor {scroll-margin-top:1rem}
.bv-nav {display:flex;flex-direction:column;gap:.2rem;margin:.6rem 0}
.bv-nav a {display:block;padding:.58rem .65rem;border-radius:6px;color:#E7E7E7!important;text-decoration:none;font-size:.92rem}
.bv-nav a:hover,.bv-nav a:focus-visible {background:#1F1F1F;color:#8AB4F8!important;outline:2px solid #8AB4F8;outline-offset:1px}
@media(max-width:700px) {.hero h1{font-size:1.8rem}[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem}[data-testid="stMetric"]{padding:.55rem}}
</style>
""", unsafe_allow_html=True)
st.markdown('<div id="home"></div><div class="hero"><h1>BioVision AI</h1><p>Biomedical computer vision · Microscopy image analysis</p></div>', unsafe_allow_html=True)
st.caption("Workflow  ·  Upload  →  Preprocess  →  Segment  →  Measure  →  Validate")

with st.sidebar:
    st.title("BioVision AI")
    st.caption("Microscopy analysis workspace")
    st.markdown("""
<nav class="bv-nav">
<a href="#home">⌂ &nbsp; Home</a>
<a href="#image-analysis">▧ &nbsp; Image Analysis</a>
<a href="#preprocessing">◌ &nbsp; Preprocessing</a>
<a href="#classical-segmentation">◫ &nbsp; Classical Segmentation</a>
<a href="#ai-segmentation">✳ &nbsp; AI Segmentation</a>
<a href="#ground-truth-validation">◎ &nbsp; Ground-truth Validation</a>
<a href="#quantitative-morphology">▤ &nbsp; Quantitative Morphology</a>
<a href="#export-reports">⇩ &nbsp; Export and Reports</a>
</nav>
""", unsafe_allow_html=True)
    st.divider()
    section = st.radio("Navigate", ["Image analysis", "Methods & limitations"])
    st.caption("Classical analysis · Optional U-Net")

if section == "Methods & limitations":
    st.header("Methods and interpretation")
    st.markdown("""
This Phase 1 workflow uses intensity thresholding, binary morphology, Euclidean distance transforms,
marker-controlled watershed, and connected-component labels. It is a transparent classical baseline;
it is not equivalent to Cellpose, U-Net, or Omnipose.

The measurement table reports geometric measurements in pixels and intensity measurements from the
uploaded image. A physical scale is applied only when a positive micrometers-per-pixel value is provided.
Inspect the segmentation mask and overlay before drawing biological conclusions. The tool makes no
diagnostic claims.
""")
    st.info("See `research/` for equations, algorithm details, references, and biological interpretation notes.")
    st.stop()

st.markdown('<div id="image-analysis" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("Image Analysis")
uploaded = st.file_uploader("Upload microscopy image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
if uploaded is None:
    st.markdown("### Start with an image")
    st.write("Upload PNG, JPG/JPEG, TIFF, or BMP. TIFF stacks are read from their first frame.")
    st.stop()
try:
    uploaded_bytes = uploaded.getvalue()
    source = load_image(uploaded_bytes, uploaded.name)
    source_digest = hashlib.sha256(uploaded_bytes).hexdigest()
except ImageValidationError as exc:
    st.error(str(exc))
    st.stop()

with st.expander("Image information", expanded=True):
    c1, c2 = st.columns([2, 1])
    c1.image(source.display, caption="Original image", use_container_width=True)
    c2.metric("Dimensions", f"{source.width} × {source.height} px")
    c2.metric("Channels", source.channels)
    c2.write(f"**Format:** {source.image_format}  \n**Mode:** {source.mode}  \n**Data type:** `{source.pixels.dtype}`")

st.markdown('<div id="preprocessing" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("Preprocessing")
pre_options = ["Grayscale conversion", "Gaussian filter", "Median filter", "CLAHE",
               "Otsu threshold", "Adaptive threshold", "Morphological opening", "Morphological closing"]
chosen = st.multiselect("Apply preprocessing methods (in this order)", pre_options,
                        default=["Grayscale conversion", "Gaussian filter"])
pc = st.columns(4)
sigma = pc[0].slider("Gaussian sigma", 0.1, 5.0, 1.0, 0.1)
median_k = pc[1].select_slider("Median kernel", options=[3, 5, 7, 9], value=3)
clahe_clip = pc[2].slider("CLAHE clip limit", 1.0, 8.0, 2.0, 0.5)
morph_k = pc[3].select_slider("Morphology kernel", options=[1, 3, 5, 7, 9], value=3)
threshold_kind = st.selectbox("Threshold mode for preprocessing", ["Otsu", "Adaptive Gaussian"])
try:
    processed = preprocess(source.display, chosen, gaussian_sigma=sigma, median_kernel=median_k,
                           clahe_clip_limit=clahe_clip, morphology_kernel=morph_k,
                           threshold_method=threshold_kind)
except (ValueError, cv_error()) as exc:
    st.error(f"Could not preprocess image: {exc}")
    st.stop()
v1, v2 = st.columns(2)
v1.image(source.display, caption="Original", use_container_width=True)
v2.image(processed, caption="Processed image", clamp=True, use_container_width=True)

st.markdown('<div id="classical-segmentation" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("Classical Segmentation")
seg = st.columns(4)
polarity = seg[0].selectbox("Foreground", ["Dark objects", "Bright objects"])
method = seg[1].selectbox("Threshold", ["Otsu", "Adaptive Gaussian"])
watershed_on = seg[2].toggle("Split touching objects with watershed", value=True)
calibration = seg[3].number_input("µm per pixel (optional)", min_value=0.0, value=0.0, step=0.01, format="%.4f")
seg2 = st.columns(4)
min_area = seg2[0].number_input("Minimum area (px²)", min_value=1, value=20, step=5)
offset = seg2[1].slider("Threshold offset", -50.0, 50.0, 0.0, 1.0)
peak_dist = seg2[2].slider("Watershed peak distance", 1, 30, 8)
block = seg2[3].select_slider("Adaptive block size", options=[11, 21, 31, 41, 51], value=31)
seg3 = st.columns(2)
open_r = seg3[0].slider("Opening radius", 0, 5, 1)
close_r = seg3[1].slider("Closing radius", 0, 5, 1)
try:
    result = segment_cells(processed, polarity=polarity, threshold_method=method,
                           threshold_offset=offset, adaptive_block_size=block,
                           min_area=int(min_area), opening_radius=open_r, closing_radius=close_r,
                           peak_distance=peak_dist, use_watershed=watershed_on)
    table = measure_objects(result.labels, source.pixels,
                            micrometers_per_pixel=calibration if calibration > 0 else None)
except (ValueError, cv_error()) as exc:
    st.error(f"Could not segment image: {exc}")
    st.stop()
figs = st.columns(3)
figs[0].image(source.display, caption="Original", use_container_width=True)
figs[1].image(result.binary_mask.astype(np.uint8) * 255, caption="Binary foreground mask", use_container_width=True)
figs[2].image(segmentation_overlay(source.display, result.labels), caption="Labelled segmentation overlay", use_container_width=True)
st.caption(f"Threshold value: {result.threshold:.2f}" if np.isfinite(result.threshold) else "Threshold mode: adaptive local threshold")

st.markdown('<div id="ground-truth-validation" class="section-anchor"></div>', unsafe_allow_html=True)
with st.expander("Ground-truth Validation", expanded=False):
    st.write("Compare this image's current classical segmentation with its matching expert annotation. Validation uses the exact image and does not resize either mask.")
    dataset_id = st.text_input("Dataset / image identifier (optional)", value=uploaded.name)
    annotation_type = st.radio("Reference annotation format", ["Combined binary mask PNG", "ZIP of individual nucleus PNG masks"], horizontal=True)
    if annotation_type == "Combined binary mask PNG":
        reference_file = st.file_uploader("Upload matching binary reference mask", type=["png"], key="combined_reference")
    else:
        reference_file = st.file_uploader("Upload ZIP containing this image's individual nucleus PNG masks", type=["zip"], key="instance_reference")
    if reference_file is not None:
        try:
            if reference_file.size > MAX_ZIP_BYTES:
                raise ValidationInputError("Reference upload exceeds the 100 MB safety limit.")
            reference_bytes = reference_file.getvalue()
            if annotation_type == "Combined binary mask PNG":
                reference_mask, reference_labels = load_binary_mask(reference_bytes, reference_file.name)
            else:
                reference_mask, reference_labels = load_instance_masks_zip(reference_bytes, result.labels.shape)
            if reference_mask.shape != result.labels.shape:
                raise ValidationInputError(f"Reference dimensions {reference_mask.shape} do not match image dimensions {result.labels.shape}; masks are never resized.")
            predicted_mask = result.labels > 0
            metrics = validate_masks(predicted_mask, reference_mask, result.labels, reference_labels)
            st.subheader("Pixel-level results")
            metric_cols = st.columns(4)
            for col, name, label_text, help_text in zip(metric_cols, ["dice", "iou", "pixel_precision", "pixel_recall"], ["Dice", "IoU", "Pixel precision", "Pixel recall"], ["Overlap balance; 1 is exact agreement.", "Intersection divided by union.", "Fraction of predicted foreground pixels that are reference foreground.", "Fraction of reference foreground pixels detected."]):
                col.metric(label_text, f"{metrics[name]:.4f}", help=help_text)
            st.write(f"TP pixels: **{metrics['true_positive_pixels']:,}** · FP pixels: **{metrics['false_positive_pixels']:,}** · FN pixels: **{metrics['false_negative_pixels']:,}**")
            st.subheader("Object-level results (one-to-one IoU matching, threshold ≥ 0.50)")
            st.write(f"Reference nuclei: **{metrics['reference_nuclei']}** · Predicted nuclei: **{metrics['predicted_nuclei']}** · Matched: **{metrics['matched_nuclei']}** · Missed: **{metrics['missed_nuclei']}** · False positives: **{metrics['false_positive_nuclei']}**")
            st.write(f"Object precision: **{metrics['object_precision']:.4f}** · Recall: **{metrics['object_recall']:.4f}** · F1: **{metrics['object_f1']:.4f}")
            st.caption("Scores summarize agreement for this image and annotation. No Dice or IoU value is universally good; interpretation depends on image type, annotation policy, and intended use. When both masks are empty, pixel Dice/IoU/precision/recall are 1.0; undefined one-sided precision or recall is reported as 0.0.")
            comparison = comparison_overlay(source.display, predicted_mask, reference_mask)
            st.markdown("**Comparison views** — Green/✓: overlap (TP) · Red/+: prediction only (FP) · Blue/−: reference only (FN)")
            view_cols = st.columns(3)
            view_cols[0].image(source.display, caption="Original microscopy image", use_container_width=True)
            view_cols[1].image(reference_mask.astype(np.uint8) * 255, caption="Ground-truth mask", use_container_width=True)
            view_cols[2].image(predicted_mask.astype(np.uint8) * 255, caption="BioVision AI prediction", use_container_width=True)
            detail_cols = st.columns(2)
            detail_cols[0].image(comparison, caption="Overlay: green=TP, red=FP, blue=FN", use_container_width=True)
            difference = np.zeros((*predicted_mask.shape, 3), dtype=np.uint8)
            difference[predicted_mask & ~reference_mask] = (255, 40, 40)
            difference[reference_mask & ~predicted_mask] = (40, 100, 255)
            detail_cols[1].image(difference, caption="Difference map: red=FP, blue=FN", use_container_width=True)
            report_df = pd.DataFrame([{"dataset_image_id": dataset_id, **metrics}])
            st.download_button("Download validation report (CSV)", report_df.to_csv(index=False).encode("utf-8"),
                               file_name="biovision_validation_report.csv", mime="text/csv")
            st.success("Validation report is ready to download.")
        except ValidationInputError as exc:
            st.error(f"Validation input error: {exc}")

st.markdown('<div id="quantitative-morphology" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("Quantitative Morphology")
stats = summary_statistics(table)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Detected objects", stats["object_count"])
k2.metric("Mean area", f"{stats['mean_area_px2']:.2f} px²" if stats["mean_area_px2"] is not None else "—")
k3.metric("Median area", f"{stats['median_area_px2']:.2f} px²" if stats["median_area_px2"] is not None else "—")
k4.metric("Mean circularity", f"{stats['mean_circularity']:.3f}" if stats["mean_circularity"] is not None else "—")
show_distributions(table)
st.dataframe(table, use_container_width=True, hide_index=True)

st.markdown('<div id="export-reports" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("Export and Reports")
csv1, csv2 = st.columns(2)
csv1.download_button("Download object measurements (CSV)", table.to_csv(index=False).encode("utf-8"),
                     file_name="biovision_object_measurements.csv", mime="text/csv")
summary_df = pd.DataFrame([stats])
csv2.download_button("Download summary statistics (CSV)", summary_df.to_csv(index=False).encode("utf-8"),
                     file_name="biovision_summary.csv", mime="text/csv")
report = build_report(filename=uploaded.name,
                      image_info={"width": source.width, "height": source.height,
                                  "channels": source.channels, "format": source.image_format,
                                  "mode": source.mode, "dtype": str(source.pixels.dtype)},
                      preprocessing=chosen,
                      segmentation={"polarity": polarity, "threshold": method,
                                    "threshold_offset": offset, "minimum_area_px2": int(min_area),
                                    "opening_radius_px": open_r, "closing_radius_px": close_r,
                                    "adaptive_block_size": block,
                                    "threshold_value": (round(result.threshold, 3)
                                                        if np.isfinite(result.threshold) else "adaptive"),
                                    "watershed": watershed_on, "peak_distance_px": peak_dist},
                      measurements=table,
                      calibration=calibration if calibration > 0 else None)
st.download_button("Download scientific analysis report (Markdown)", report.encode("utf-8"),
                   file_name="biovision_analysis_report.md", mime="text/markdown")

st.markdown('<div id="ai-segmentation" class="section-anchor"></div>', unsafe_allow_html=True)
st.header("AI Segmentation")
st.caption("Phase 3 · U-Net semantic prediction with watershed instance separation")
st.caption("The current microscopy upload is reused. Deep learning runs only with trained weights; it never substitutes the classical mask.")
selected_method = st.radio("Segmentation method", ["Classical", "Deep Learning"], horizontal=True, key="phase3_method")
weights_path = Path(os.environ.get("BIOVISION_UNET_WEIGHTS", "models/unet_best.pt"))
if selected_method == "Classical":
    st.info(f"Classical prediction from this image: {result.object_count} objects. This is the Phase 1 result above.")
else:
    st.write("**Model:** Four-level U-Net with encoder-decoder skip connections · binary foreground probabilities")
    st.write(f"**Weights:** `{weights_path}` · **Device:** CPU (GPU used when PyTorch detects CUDA)")
    if not weights_path.is_file():
        st.warning("No trained weights are available. Train a model with `train_unet.py` and point BIOVISION_UNET_WEIGHTS to its checkpoint. AI inference is unavailable until then.")
    else:
        ai_controls = st.columns(2)
        input_size = ai_controls[0].select_slider("U-Net input size", options=[128, 256, 512], value=256)
        probability_threshold = ai_controls[1].slider("Probability threshold", 0.05, 0.95, 0.5, 0.05)
        ai_min_distance = st.slider("Minimum watershed peak spacing (pixels)", 1, 20, 5)
        if st.button("Run AI segmentation", type="primary"):
            try:
                from services.unet import load_checkpoint, predict_mask, separate_instances
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model, model_config = load_checkpoint(weights_path, device)
                probs, _ = predict_mask(model, source.display, probability_threshold,
                                        int(input_size), device)
                _, ai_labels = separate_instances(probs, probability_threshold,
                                                  min_distance=ai_min_distance)
                ai_mask = ai_labels > 0
                st.session_state["biovision_ai_mask"] = ai_mask
                st.session_state["biovision_ai_labels"] = ai_labels
                st.session_state["biovision_ai_probs"] = probs
                st.session_state["biovision_ai_config"] = model_config
                st.session_state["biovision_ai_source_digest"] = source_digest
                st.success(f"AI inference complete on {device}.")
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                st.error(f"AI inference failed: {exc}")
    if ("biovision_ai_mask" in st.session_state and
            st.session_state.get("biovision_ai_source_digest") == source_digest):
        ai_mask = st.session_state["biovision_ai_mask"]
        ai_labels = st.session_state["biovision_ai_labels"]
        ai_cols = st.columns(3)
        ai_cols[0].image(source.display, caption="Original", use_container_width=True)
        ai_cols[1].image((result.labels > 0).astype(np.uint8) * 255, caption="Classical segmentation", use_container_width=True)
        ai_cols[2].image(ai_mask.astype(np.uint8) * 255, caption="U-Net + watershed instance mask", use_container_width=True)
        st.image(segmentation_overlay(source.display, ai_labels), caption="U-Net instance overlay", use_container_width=True)
        st.metric("U-Net detected objects", int(ai_labels.max()))
        output_png = BytesIO(); from PIL import Image
        Image.fromarray((ai_mask.astype(np.uint8) * 255)).save(output_png, format="PNG")
        object_table = measure_objects(ai_labels, source.pixels)
        output_zip = BytesIO()
        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predicted_mask.png", output_png.getvalue())
            zf.writestr("object_measurements.csv", object_table.to_csv(index=False))
        ai_dl = st.columns(2)
        ai_dl[0].download_button("Download predicted mask (PNG)", output_png.getvalue(), "biovision_unet_mask.png", "image/png")
        ai_dl[1].download_button("Download segmentation result (ZIP)", output_zip.getvalue(), "biovision_unet_result.zip", "application/zip")
        with st.expander("Evaluate U-Net prediction against a matching expert mask"):
            eval_file = st.file_uploader("Matching reference PNG or ZIP of per-object PNG masks", type=["png", "zip"], key="unet_reference")
            if eval_file is not None:
                try:
                    if eval_file.size > MAX_ZIP_BYTES: raise ValidationInputError("Reference upload exceeds 100 MB.")
                    if eval_file.name.lower().endswith(".zip"):
                        ref_mask, ref_labels = load_instance_masks_zip(eval_file.getvalue(), ai_mask.shape)
                    else:
                        ref_mask, ref_labels = load_binary_mask(eval_file.getvalue(), eval_file.name)
                    metrics = validate_masks(ai_mask, ref_mask, ai_labels, ref_labels)
                    st.write(f"Dice {metrics['dice']:.4f} · IoU {metrics['iou']:.4f} · Pixel precision {metrics['pixel_precision']:.4f} · Recall {metrics['pixel_recall']:.4f} · Object F1 {metrics['object_f1']:.4f}")
                except ValidationInputError as exc:
                    st.error(f"Could not evaluate U-Net output: {exc}")
