"""
Two-stage live webcam: YOLO finds cards (1 class), embeddings identify each crop.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from card_embed import embed
from live_detect_webcam import get_font   # reuse your Unicode font loader

DETECTOR = r"D:\PokemonvJ\runs\card_only\weights\best.pt"  
INDEX = r"D:\PokemonvJ\card_index.npz"
CAMERA_INDEX = 1
DET_CONF = 0.4
MIN_SIM = 0.6       # below this the label shows "?"; tune by watching printed scores
PAD = 0.03           # extra margin around each crop (fraction of box size)


def main():
    det = YOLO(DETECTOR)
    data = np.load(INDEX)
    index, names = data["emb"], data["labels"]

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        print("Could not open camera.")
        return

    cv2.namedWindow("Two-stage", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Two-stage", 1280, 720)
    font = get_font()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        res = det(frame, conf=DET_CONF, imgsz=960, verbose=False)[0]

        boxes, crops = [], []
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            px, py = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
            x1, y1 = max(x1 - px, 0), max(y1 - py, 0)
            x2, y2 = min(x2 + px, W), min(y2 + py, H)
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            boxes.append((x1, y1, x2, y2))
            crops.append(Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)))

        labels = []
        if crops:
            sims = embed(crops) @ index.T          # cosine similarity (vectors are normalized)
            best = sims.argmax(1)
            for i, k in enumerate(best):
                s = float(sims[i, k])
                labels.append(f"{names[k]} {s:.2f}" if s >= MIN_SIM else f"? {s:.2f}")

        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for (x1, y1, _, _), text in zip(boxes, labels):
            tb = d.textbbox((x1, y1), text, font=font)
            d.rectangle([tb[0] - 3, max(tb[1] - 3, 0), tb[2] + 3, tb[3] + 3], fill=(0, 0, 0))
            d.text((x1, y1), text, font=font, fill=(0, 255, 0))
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        cv2.imshow("Two-stage", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
