"""
Prepares the model files the Android app needs, in app/src/main/assets:

  detector.onnx   your one-class YOLO card detector (the best.pt from the card_only run).
  embedder.onnx   DINOv2-small -> embedding of one card crop. It has to be the exact model that
                  built your card_index.npz, so it is loaded the same way card_embed.py loads it.
  index.bin +     your reference index (card_index.npz). Already included in the project; only
  labels.txt      re-export it if you rebuild the index.

Run it in the same environment you use for training (pokemon-ml). With no options it does the
first-time setup: detector + embedder + self-check.

  python export_models.py
  python export_models.py --weights D:\\PokemonvJ\\runs\\card_only\\weights\\best.pt   # if it cannot find best.pt
  python export_models.py --detector --imgsz 960      # re-export only the detector, larger input
  python export_models.py --index                     # after rebuilding card_index.npz
  python export_models.py --check                     # only run the self-check

The self-check embeds a few of your real reference card images the way the phone does
and compares them with the rows already stored in the index. A healthy export scores
about 0.99+ ("OK"). If it prints "MISMATCH", do not trust the app until that is fixed.
"""
import argparse
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "app" / "src" / "main" / "assets"

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- embedder

def load_dinov2():
    from transformers import AutoModel
    try:
        return AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager")
    except (TypeError, ValueError):
        return AutoModel.from_pretrained("facebook/dinov2-small")


def export_embedder(out_path: Path, model=None):
    import torch

    if model is None:
        model = load_dinov2()
    model = model.eval().cpu()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            cls = self.m(pixel_values=pixel_values).last_hidden_state[:, 0]  # same as card_embed.py
            return torch.nn.functional.normalize(cls, dim=-1)

    wrapper = Wrapper(model).eval()
    dummy = torch.randn(2, 3, 224, 224)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        input_names=["pixel_values"],
        output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "n"}, "embedding": {0: "n"}},
        opset_version=17,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, dummy, str(out_path), dynamo=False, **kwargs)
        except TypeError:  # older torch has no 'dynamo' argument
            torch.onnx.export(wrapper, dummy, str(out_path), **kwargs)

    # make sure ONNX Runtime reproduces the PyTorch output
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for n in (1, 3):
        x = torch.randn(n, 3, 224, 224)
        a = sess.run(None, {"pixel_values": x.numpy()})[0]
        with torch.no_grad():
            b = wrapper(x).numpy()
        diff = float(np.abs(a - b).max())
        print(f"  embedder ONNX vs PyTorch, batch {n}: max diff {diff:.2e}")
        if diff > 1e-3:
            raise SystemExit("ONNX output does not match PyTorch. Do not use this file.")
    print(f"Saved {out_path}  ({out_path.stat().st_size / 1e6:.0f} MB)")


# --------------------------------------------------------------------------- detector / index

def find_weights(weights):
    """Use --weights if given, otherwise the newest runs/**/card_only*/weights/best.pt under D:\\PokemonvJ."""
    if weights is not None:
        return weights
    found = sorted(Path(r"D:\PokemonvJ\runs").glob("**/card_only*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("Could not find the card_only best.pt. Pass it with --weights <path to best.pt>.")
    print(f"Using detector weights: {found[-1]}")
    return found[-1]


def export_detector(weights: Path, imgsz: int):
    from ultralytics import YOLO
    p = YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=17, dynamic=False, half=False, simplify=False)
    ASSETS.mkdir(parents=True, exist_ok=True)
    dst = ASSETS / "detector.onnx"
    Path(p).replace(dst)
    print(f"Saved {dst}  (input {imgsz}x{imgsz})")


def export_index(npz_path: Path):
    d = np.load(npz_path)
    emb = d["emb"].astype("<f4")
    labels = [str(x) for x in d["labels"]]
    n, dim = emb.shape
    ASSETS.mkdir(parents=True, exist_ok=True)
    with open(ASSETS / "index.bin", "wb") as f:
        f.write(np.array([n, dim], dtype="<i4").tobytes())
        f.write(emb.tobytes())
    (ASSETS / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"Saved index.bin / labels.txt  ({n} rows x {dim}, {len(set(labels))} cards)")


# --------------------------------------------------------------------------- self-check

def resize_like_phone(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Mirrors CardEngine.resizeSmooth: halve while possible, then one bilinear step."""
    import cv2
    cur = rgb
    while cur.shape[1] // 2 >= size and cur.shape[0] // 2 >= size:
        cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(cur, (size, size), interpolation=cv2.INTER_LINEAR)


def preprocess_like_phone(rgb: np.ndarray) -> np.ndarray:
    x = resize_like_phone(rgb).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)


def self_check(embedder_path: Path, refs_dir: Path, npz_path: Path, count: int = 8):
    import onnxruntime as ort
    from PIL import Image

    d = np.load(npz_path)  # the npz is the source of truth
    emb, labels = d["emb"], [str(x) for x in d["labels"]]
    first_row = {}
    for i, l in enumerate(labels):
        first_row.setdefault(l, i)  # row 0 of every card = the clean, un-augmented reference

    files = {p.stem: p for p in refs_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
    names = [n for n in first_row if n in files]
    if not names:
        raise SystemExit(f"No reference images in {refs_dir} match the names in the index.")
    random.seed(1)
    picked = random.sample(names, min(count, len(names)))

    sess = ort.InferenceSession(str(embedder_path), providers=["CPUExecutionProvider"])
    worst = 1.0
    for name in picked:
        rgb = np.array(Image.open(files[name]).convert("RGB"))
        v = sess.run(None, {"pixel_values": preprocess_like_phone(rgb)[None]})[0][0]
        v = v / np.linalg.norm(v)
        cos = float(v @ emb[first_row[name]])
        top = labels[int(np.argmax(emb @ v))]
        worst = min(worst, cos)
        print(f"  {name:38s} cosine with stored vector {cos:.4f}   top-1 {'OK' if top == name else 'WRONG: ' + top}")
    if worst >= 0.97:
        print("Self-check OK: the phone's embeddings match your index.")
    else:
        print("MISMATCH: embeddings differ from the index. Make sure card_index.npz was built with")
        print("facebook/dinov2-small through card_embed.py, then rebuild it or re-export.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", action="store_true")
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--weights", type=Path, default=None, help="card detector best.pt (auto-detected if omitted)")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size; 640 is fast, 960 is what you trained at")
    ap.add_argument("--npz", type=Path, default=Path(r"D:\PokemonvJ\card_index.npz"))
    ap.add_argument("--refs", type=Path, default=Path(r"D:\PokemonvJ\makedat\Decks"))
    a = ap.parse_args()

    if not (a.embedder or a.detector or a.index or a.check):
        a.detector = a.embedder = a.check = True

    if a.detector:
        export_detector(find_weights(a.weights), a.imgsz)
    if a.index:
        export_index(a.npz)
    if a.embedder:
        export_embedder(ASSETS / "embedder.onnx")
    if a.check:
        self_check(ASSETS / "embedder.onnx", a.refs, a.npz)
    print("Done. Now open the PokeScan folder in Android Studio.")


if __name__ == "__main__":
    main()
