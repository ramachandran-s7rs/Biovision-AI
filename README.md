# BioVision AI

**Biomedical Computer Vision and Microscopy Image Analysis — Phases 1–3**

BioVision AI is a lightweight Streamlit application for classical microscopy image preprocessing, threshold-based object segmentation, watershed splitting, morphology measurements, and CSV/Markdown export. The segmentation uses the uploaded pixels and does not download pretrained models. It is a classical baseline and is not equivalent to Cellpose, U-Net, or Omnipose.

## Architecture

- `app.py`: Streamlit interface and analysis workflow.
- `services/`: image validation, preprocessing, segmentation, morphology, and report generation.
- `components/`: image overlays and scientific plots.
- `research/`: equations, algorithm specification, literature, and interpretation limits.
- `tests/`: pytest checks using generated images with known dimensions and shapes.
- `services/validation.py`: reference-mask loading and pixel/object-level validation.
- `services/unet.py`, `services/dataset.py`, `train_unet.py`: U-Net, BBBC038 reader, and reproducible training workflow.

The upload decoder retains source pixel values and dtype for intensity analysis. An 8-bit display view is separately produced for visualization and classical OpenCV processing. Multi-page TIFF files use their first frame.

## Install and run

Python 3.11 is recommended for Streamlit Community Cloud. From this directory:

```bash
# Windows PowerShell: py -3.11 -m venv .venv
# macOS/Linux: python3.11 -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

To run the synthetic-image tests:

```bash
python -m pip install pytest
python -m pytest -q
```

For Community Cloud, select this repository, set `app.py` as the main file, and use Python 3.11. The dependency set runs on CPU and includes no model downloads, paid APIs, data bundle, secrets, or local absolute paths.

## Workflow

1. Upload PNG, JPG/JPEG, TIFF, or BMP.
2. Choose preprocessing steps and parameters.
3. Set foreground polarity, threshold method, morphology cleanup, watershed settings, and optional µm/pixel calibration.
4. Inspect the binary mask, labelled overlay, and object table.
5. Download object measurements, summary statistics, and a Markdown analysis report.

The optional physical calibration is a scalar in micrometers per pixel. Use it only when known for the image acquisition. Without it, geometric measurements remain in pixels.

## Pandas and Windows Application Control

Pandas is used for morphology result tables, summary statistics, plotting inputs, CSV exports, and scientific report summaries. Streamlit's `st.dataframe` path also imports and converts data to Pandas DataFrames, so removing BioVision AI's direct Pandas usage would not avoid this dependency while preserving the interactive table. Keep Pandas in `requirements.txt` for Streamlit Community Cloud and supported environments. If Windows Application Control blocks a compiled `pandas._libs` extension on a local machine, this application cannot bypass that security policy; use an approved Python environment or run the app in Streamlit Community Cloud. No calculations or table behavior are replaced.

## Ground-truth validation

The validation expander in the image-analysis flow compares the current classical segmentation directly with the uploaded matching reference. Use either a combined binary PNG or a ZIP containing per-nucleus PNG files. BBBC038's native training annotations are stored as one PNG mask per nucleus inside the image ID's `masks/` folder; its masks are non-overlapping and each mask denotes one nucleus. In ZIP mode each PNG remains one object identity, and the union is evaluated at pixel level. A combined binary mask has no instance identity, so its 8-connected foreground components define reference objects. The app does not automatically confirm that an annotation belongs to the uploaded image; verify the BBBC038 image ID before upload.

Object matching uses the Hungarian assignment to maximize total pairwise IoU, with each assigned pair counted when IoU ≥ 0.50. Pixel Dice/IoU are 1 when both masks are empty. For precision or recall with a zero denominator, the score is 1 only when both masks are empty, otherwise 0. ZIP input accepts PNG files only, enforces size/entry/pixel limits, rejects unsafe paths, mismatched dimensions, and overlapping instance masks. No annotations are changed or resized.

The validation tests use synthetic masks. To validate a real BBBC038 case, upload its microscopy image in Image analysis, expand Ground-truth segmentation validation, enter its image ID, and upload either the semantic union PNG or a ZIP of only that ID's native `masks/*.png` files. Compare the displayed metrics and overlay; scores depend on image content and annotation policy and have no universal pass threshold.

## Validation status

The repository includes tests for image decoding and invalid content, preprocessing output, synthetic disk segmentation, empty/no-object images, and known rectangle morphology/intensity. Run the command above in an environment with the declared dependencies installed.

## Scope and limitations

Global/adaptive thresholding and watershed are sensitive to background variation, illumination, contrast, touching structures, staining, and parameter choices. An object is a segmented connected region, not necessarily a biological cell. Review the overlay and mask. Outputs are image-analysis measurements and are not diagnoses.

## Phase 3 — U-Net segmentation

The optional model is a four-level encoder/decoder U-Net with skip connections, batch normalization, and sigmoid foreground probabilities. Its semantic probability map is thresholded and separated into instances using distance-transform watershed, with adjustable peak spacing. Inference is CPU compatible and selects CUDA when available. It resizes grayscale model input to the chosen square size and resizes probabilities back to the source dimensions; masks are resized with nearest-neighbor interpolation for training. Classical segmentation remains separate and is evaluated alongside U-Net on the same held-out images by the training script. The app clearly reports missing weights and never substitutes a classical result for AI inference.

### BBBC038 data preparation and training

Obtain BBBC038 / Kaggle 2018 Data Science Bowl stage 1 training data from the [Broad Bioimage Benchmark Collection BBBC038 page](https://bbbc.broadinstitute.org/BBBC038). Its native training layout has one image PNG and a `masks/` directory of per-nucleus PNG files under each image ID. Each mask file denotes one nucleus; the masks are non-overlapping. This loader combines the individual masks as a binary target and validates matching dimensions. Do not use stage 1 test images as training labels; those labels are withheld/encoded separately.

Extract the training archive so it looks like `stage1_train/<image-id>/images/<image-id>.png` and `stage1_train/<image-id>/masks/<nucleus-id>.png`. Then run:

```bash
python -m pip install -r requirements.txt
python train_unet.py --data /path/to/stage1_train --epochs 40 --batch-size 4 --size 256 --seed 42
```

Training splits by image ID into train/validation/test subsets (70/15/15), fixes random seeds, uses AdamW and binary cross entropy, early stops on validation loss, saves the best checkpoint to `models/unet_best.pt`, and writes `models/training_config.json`, `models/training_history.json`, `models/training_history.png`, and `models/test_metrics.json`. Test metrics include U-Net and classical results for the same held-out images. Keep the dataset out of Git; `models/` is git-ignored by default. To load another checkpoint locally, set `BIOVISION_UNET_WEIGHTS` to its path before launching Streamlit. No trained checkpoint is included in this repository.

### Google Colab workflow

Open [`colab_train_unet.ipynb`](colab_train_unet.ipynb) in Google Colab, select a GPU runtime if available, and run its cells from top to bottom. Clone your BioVision AI GitHub repository when prompted. Mount Drive and place the official `stage1_train.zip` at `MyDrive/BBBC038/stage1_train.zip`, or upload that ZIP when the notebook prompts. The notebook validates the archive and every image/mask pair before running the existing `train_unet.py`; it does not automatically download the dataset. Training and evaluation can take substantial time. Do not present a reduced `MAX_IMAGES` pilot as a full-dataset benchmark.

After successful completion, download `biovision_unet_colab_artifacts.zip`. Extract it into your local project and place `unet_best.pt` at `BioVision-AI/models/unet_best.pt`. Run `streamlit run app.py`, select **Deep Learning**, and confirm the UI reports the checkpoint path and produces a U-Net + watershed prediction. For Streamlit Community Cloud to use the trained model, the checkpoint must also be available to the deployed app. Since `models/` is git-ignored and model files should not be committed as ordinary Git blobs, use Git LFS for `models/unet_best.pt` (Community Cloud supports LFS) or leave cloud AI inference unavailable until weights are configured; the app will never substitute classical output.

The notebook verifies checkpoint compatibility with BioVision AI's `load_checkpoint` function. It writes real held-out metrics only after training and evaluation complete; no results are prefilled.

### Reproducibility, hardware, and limitations

The training checkpoint stores the seed, input size, batch size, patience, and split image IDs. Reported held-out metrics apply only to that random split and should not be treated as independent published performance without a planned split and review for dataset leakage. Training can be slow and memory intensive on CPU; a CUDA GPU is supported but optional. Community Cloud is intended for lightweight inference, not full BBBC038 training; train locally and supply a suitable checkpoint when deploying. Model performance is unverified until weights are trained and evaluated on valid held-out annotations. No equivalence to Cellpose or other established systems is claimed.

Phase 2 comparisons require the exact matching image annotation. Prior same-image comparisons are not benchmark results and must not be cited as scientific performance.
