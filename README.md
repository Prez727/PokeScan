# PokeScan: Two-Stage Pokémon Trading Card Detection & Identification (Desktop + On-Device Android)

A two-stage computer vision pipeline for real-time **Pokémon Trading Card Game (TCG)** detection and fine-grained card identification across **577 unique cards**, featuring both a **Python/Webcam desktop inference pipeline** and an **offline Android mobile scanner (`PokeScan`)** powered by YOLO26s, DINOv2-small embeddings, and ONNX Runtime.

---

## 📋 Overview

Identifying hundreds of visually similar trading cards directly with a single-stage multi-class object detector struggles under webcam glare, perspective tilt, motion blur, and high class cardinality (577 card classes). To solve this, this project evolves from a single-stage 577-class YOLO26s baseline (V1) into a **two-stage detect-then-identify architecture (V2)**:

1. **Stage 1 - Card Localization (YOLO26s Single-Class Detector):** Detects all cards in a frame using a single `"card"` class trained on **4,808 synthetic scenes** (4,085 train / 723 val) generated with realistic perspective warps, glare, motion blur, and JPEG compression artifacts.
2. **Stage 2 - Fine-Grained Identification (DINOv2-small Vector Search):** Extracts L2-normalized CLS embeddings from each cropped card using `facebook/dinov2-small` and matches them via cosine similarity against a precomputed reference index of **5,193 embeddings** (577 reference cards x 9 views each).
3. **Edge Deployment (`PokeScan` Android App):** Exports both models to ONNX (`detector.onnx` and `embedder.onnx`) and runs the full detection + embedding + 6-frame temporal voting tracker completely offline on Android via CameraX and ONNX Runtime.

### Key Features

- **Two-Stage Detection & Retrieval**: Decouples card localization (1-class YOLO26s) from card identity matching (`facebook/dinov2-small`), raising card detection mAP@50 to **99.50%** (mAP@50-95: **98.23%**).
- **Synthetic Data Generation Pipeline**: Generates annotated multi-card scenes (`1280x720`, 1-6 cards/scene) with perspective warping, synthetic glare lines, directional motion blur, brightness/contrast jitter, and JPEG recompression.
- **Augmented Embedding Index**: Builds a compact reference index (`card_index.npz` / `index.bin`, ~8 MB) using 1 clean + 8 augmented copies per card to stay robust to real camera conditions.
- **Real-Time Desktop Webcam Inference**: Supports both V1 single-stage (`live_detect_webcam.py`) and V2 two-stage (`live_detectV2.py`) live detection with Unicode-safe card name rendering.
- **Offline On-Device Android App (`PokeScan`)**: Runs completely on-phone (no internet, no backend server) with CameraX, ONNX Runtime, a 6-frame rolling vote tracker to prevent label flickering, and live sliders for detection confidence and cosine similarity threshold.

---

## 🎯 Key Contributions

- **Decoupled High-Cardinality Card Recognition**: Demonstrates that replacing a 577-class YOLO head with a 1-class card detector + frozen DINOv2-small embedding retrieval significantly improves localization reliability and makes adding new cards possible by rebuilding the embedding index without retraining the detector.
- **Domain-Randomized Synthetic Training Pipeline**: Simulates real physical capture artifacts (perspective distortion, specular glare, motion blur, compression noise) from clean reference card PNGs.
- **Cross-Platform Desktop-to-Mobile Consistency**: Mirrors the exact Python preprocessing (`224×224` resize, ImageNet normalization, L2 normalization) inside `CardEngine.kt` and verifies parity using `PokeScan/tools/export_models.py` self-checks.

---

## Project Architecture / Research Workflow

```mermaid
flowchart LR
    A["577 Clean Card Images\n+ Backgrounds"] --> B["Synthetic Scene Generator\n(Perspective, Glare, Blur, JPEG)"]
    B --> C["make_datasetV2.py\nRelabel to 1 class ('card')"]
    C --> D["trainV2.py\nTrain YOLO26s Card Detector"]
    A --> E["build_index.py\nDINOv2-small + 8 Augmentations/Card"]
    D --> F["best.pt / detector.onnx"]
    E --> G["card_index.npz / index.bin + labels.txt"]
    F --> H["Two-Stage Live Inference\nDesktop (live_detectV2.py)\nAndroid (PokeScan ONNX Runtime)"]
    G --> H
```

1. **Input & Synthetic Data Generation** (`notebooks/Pokemon_Detector_V1.ipynb`, `make_datasetV2.py`):
   - **Input:** 577 reference Pokémon card images + scene backgrounds.
   - **Output:** `datasetV2` containing 4,085 training scenes and 723 validation scenes with single-class `"card"` YOLO bounding box annotations.
2. **Stage 1 - Card Detector Training** (`trainV2.py`):
   - **Tool:** Ultralytics `YOLO("yolo26s.pt")` at `imgsz=960`, 40 epochs.
   - **Output:** `runs/card_only/weights/best.pt`.
3. **Stage 2 - Embedding Index Construction** (`card_embed.py`, `build_index.py`):
   - **Tool:** Hugging Face `transformers` (`facebook/dinov2-small`) + `torchvision` augmentations.
   - **Output:** `card_index.npz` (5,193 normalized embedding vectors + labels).
4. **Export & Mobile Deployment** (`PokeScan/tools/export_models.py`, `PokeScan/`):
   - **Tool:** PyTorch ONNX export (opset 17), Ultralytics ONNX export, Kotlin + CameraX + ONNX Runtime Android.
   - **Output:** On-device Android application (`PokeScan`) running `detector.onnx`, `embedder.onnx`, `index.bin`, and `labels.txt` offline.

---

## 🚀 Installation

### Requirements

- **Python**: 3.10+ (tested on Python 3.10 / 3.11)
- **PyTorch & TorchVision**: with CUDA support recommended for training
- **Ultralytics**: YOLO26s support
- **Transformers** (`facebook/dinov2-small`), **OpenCV**, **NumPy**, **Pillow**, **ONNX Runtime**
- **Android Build (for `PokeScan`):** Android Studio with JDK 17+, Android SDK (`compileSdk 34`, `minSdk 26`)

### Setup

1. Clone the repository:
```bash
git clone <repository-url, e.g. https://github.com/yourusername/pokemon-card-detector.git>
cd <repository-folder>
```

2. Create a conda (or virtual) environment:
```bash
conda create -n pokemon-ml python=3.10 -y
conda activate pokemon-ml
```

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

4. *(Optional - Android App)* Open the `PokeScan/` folder in Android Studio (JDK 17+), wait for Gradle sync, select the **release** build variant, and run on an `arm64-v8a` Android device.

---

## 📊 Dataset Preparation

### Synthetic Pokémon Card Scene Dataset (`datasetV2`)

The dataset is a **primary dataset** whose base reference card images (**577 clean Pokémon TCG cards**) were collected directly through **web scraping** from Pokémon TCG card database websites (not downloaded as an existing pre-labeled object detection dataset). From those 577 scraped card images, multi-card scenes (`1280x720`) were programmatically synthesized by compositing **1 to 6** randomly transformed cards onto background images with:
- Random scale (`0.15`-`0.35` of scene height) and perspective warp (`max_warp = 0.15`)
- Brightness (`0.6`-`1.4`) and contrast (`0.85`-`1.15`) jitter
- Synthetic specular glare streaks (`p = 0.4`), directional motion blur (`p = 0.3`, kernel `3/5/7`), and JPEG recompression (`p = 0.5`, quality `35`-`75`)

| Dataset Version | Classes | Train Samples | Val Samples | Total Scenes | Format |
|---|---|---|---|---|---|
| V1 (`synthetic_dataset`) | 577 card IDs | ~4,085 | ~723 | 4,808 | YOLO `.jpg` + `.txt` |
| V2 (`datasetV2` / `card_only_dataset`) | 1 (`card`) | 4,085 | 723 | 4,808 | YOLO `.jpg` + `.txt` |
| Reference Embedding Index (`card_index.npz`) | 577 unique cards | - | - | 5,193 vectors (9/card) | `.npz` / `.bin` + `labels.txt` |

### Download

> **Note:** Because the full `datasetV2` image folder is ~1.09 GB (9,616 files), it is excluded from GitHub via `.gitignore`. Upload `datasetV2` and your reference card folder (`makedat/Decks`) to Google Drive / Kaggle and update the link below.

**Datasets:** [Insert Google Drive / Kaggle Dataset Link Here]

Once downloaded (or generated via `notebooks/Pokemon_Detector_V1.ipynb` and `make_datasetV2.py`), organize the data as follows:

```
PokemonvJ/
├── makedat/
│   ├── Decks/            # 577 clean reference card PNGs (1 image per card)
│   └── backgrounds/      # Background images for scene synthesis
├── synthetic_dataset/    # Multi-class YOLO scenes (577 classes)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml
└── datasetV2/            # Single-class ('card') YOLO scenes
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

---

## 🏋️ Training

1. **Convert multi-class labels to single-class `"card"` labels:**
```bash
python make_datasetV2.py
```

2. **Train the Stage 1 YOLO26s Card Detector:**
```bash
python trainV2.py
```
Key training configuration (`trainV2.py` / `runs/card_only/args.yaml`):
- **Base model:** `yolo26s.pt`
- **Epochs:** `40`
- **Image size (`imgsz`):** `960`
- **Batch size:** `8` (`device=0`, `amp=True`, `cos_lr=True`)
- **Augmentations:** `fliplr=0.0`, `flipud=0.0`, `degrees=0`, `mosaic=0.5`, `close_mosaic=10`

If training is interrupted, resume from `last.pt` using:
```bash
python continueV2.py
```

3. **Build the Stage 2 DINOv2-small Reference Index:**
```bash
python build_index.py
```
This embeds all 577 reference card images (1 original + 8 augmented views per card = 5,193 vectors) using `facebook/dinov2-small` and saves `card_index.npz`.

4. **Run Live Webcam Inference (Desktop):**
```bash
python live_detectV2.py
```

5. **Export Models for Android (`PokeScan`):**
```bash
cd PokeScan/tools
python export_models.py --weights ..\..\runs\card_only\weights\best.pt --npz ..\..\card_index.npz --refs <path-to-reference-cards>
```

---

## 📊 Results

### Quantitative Comparison (V1 Single-Stage vs. V2 Two-Stage Detector)

| Model / Stage | Task | Epochs | Input Size | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|---|
| **V1 Baseline (`runs/detect/train-2`)** | 577-class card detection + classification | 50 | 960×960 | 0.9071 | 0.8330 | 0.9173 | 0.9026 |
| **V2 Stage 1 (`runs/card_only`)** | 1-class `"card"` localization | 40 | 960×960 | **0.9983** | **0.9904** | **0.9950** | **0.9823** |

*Note: V2 separates detection (`0.9950` mAP@50) from card identity matching (`facebook/dinov2-small` cosine similarity against 5,193 reference embeddings), avoiding inter-class confusion inside the detector head.*

### Training & Evaluation Plots (V2 Card Detector - `runs/card_only`)

<p align="center">
  <img src="runs/card_only/results.png" alt="V2 Card Detector Training Results" width="85%">
</p>

<p align="center">
  <img src="runs/card_only/BoxPR_curve.png" alt="V2 Box Precision-Recall Curve" width="45%">
  <img src="runs/card_only/confusion_matrix_normalized.png" alt="V2 Normalized Confusion Matrix" width="45%">
</p>

### On-Device Android Deployment (`PokeScan`)

The exported ONNX pipeline (`detector.onnx` + `embedder.onnx` + `index.bin` + `labels.txt`) runs completely offline on Android (`arm64-v8a`) with live bounding boxes, card names, similarity scores, top alternatives, and 6-frame temporal smoothing.

---

## 🏗️ Project Structure

```
.
├── build_index.py                  # Build DINOv2-small reference index (card_index.npz)
├── card_embed.py                   # DINOv2-small CLS embedding extraction helper
├── card_index.npz                  # Precomputed reference embeddings (5,193 x 384)
├── continueV2.py                   # Resume interrupted YOLO26s training
├── live_detectV2.py                # Two-stage live webcam detection + embedding matching
├── live_detect_webcam.py           # V1 single-stage live webcam detector + font helper
├── make_datasetV2.py               # Relabel synthetic dataset into single-class ('card')
├── trainV2.py                      # Train YOLO26s single-class card detector
├── requirements.txt                # Python dependencies
├── LICENSE                         # License file
├── README.md                       # Project documentation
├── notebooks/
│   └── Pokemon_Detector_V1.ipynb   # Synthetic dataset generation & V1 experiment notebook
├── runs/
│   ├── card_only/                  # V2 1-class card detector metrics, curves, & best.pt
│   │   ├── weights/best.pt         # Trained YOLO26s card detector weights
│   │   ├── args.yaml               # Training hyperparameters
│   │   ├── results.csv             # Per-epoch training & validation metrics
│   │   └── *.png / *.jpg           # Training & evaluation curves
│   └── detect/train-2/             # V1 577-class baseline metrics & plots
└── PokeScan/                       # Offline Android card scanner app (Kotlin + ONNX Runtime)
    ├── app/
    │   ├── build.gradle.kts
    │   └── src/main/
    │       ├── AndroidManifest.xml
    │       ├── assets/
    │       │   ├── detector.onnx   # Exported YOLO26s card detector (ONNX)
    │       │   ├── embedder.onnx   # Exported DINOv2-small embedder (ONNX)
    │       │   ├── index.bin       # Binary embedding index for Android
    │       │   └── labels.txt      # Card labels corresponding to index rows
    │       ├── java/com/pokescan/app/
    │       │   ├── CardEngine.kt   # Two-stage ONNX pipeline + 6-frame tracker
    │       │   ├── MainActivity.kt # CameraX capture + confidence/similarity sliders
    │       │   └── OverlayView.kt  # Real-time bounding box & label overlay
    │       └── res/                # Android layouts & resources
    ├── tools/
    │   └── export_models.py        # Export & verify ONNX models and binary index
    ├── build.gradle.kts
    ├── settings.gradle.kts
    ├── gradle.properties
    ├── gradlew / gradlew.bat
    └── README.md                   # Android-specific setup & tuning guide
```

---

## 📝 Citation

If you use this project or codebase in your research or coursework, please cite:

```bibtex
@misc{pokescan2026,
  title={Two-Stage Pokémon Trading Card Detection and Identification using YOLO26s and DINOv2},
  author={Danish, Alaika, Ramazar, Muttaqie, Dzacky},
  year={2026}
}
```

---

## 🙏 Acknowledgments

- **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN).**
- Ultralytics YOLO for object detection training and ONNX export tooling.
- Meta AI (`facebook/dinov2-small`) and Hugging Face Transformers for visual feature embeddings.
- Microsoft ONNX Runtime and Android CameraX for on-device mobile inference.

---

## 📧 Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact: [dannishanania@gmail.com](mailto:dannishanania@gmail.com)

---

## 📜 License

This project is released under the MIT License. See [LICENSE](LICENSE) file for details.
