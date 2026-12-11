"""
Live detection loop for a REAL physical card board, using a webcam
(or phone camera via a phone-as-webcam app) instead of screen capture.

Updated for higher resolution inference (imgsz=1280), high confidence filtering,
and a resizable OpenCV output window.
"""

import platform
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

MODEL_PATH = r"D:\Pokemonv2\best.pt"
CAMERA_INDEX = 2  
CONFIDENCE_THRESHOLD = 0.1
INFERENCE_SIZE = 640      

BOX_COLOR = (0, 255, 0)     
FONT_SIZE = 20


def _default_font_path():
    system = platform.system()
    if system == "Windows":
        candidates = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"]
    elif system == "Darwin":
        candidates = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


_FONT = None


def get_font(size=FONT_SIZE):
    global _FONT
    if _FONT is None:
        path = _default_font_path()
        try:
            _FONT = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        except OSError:
            _FONT = ImageFont.load_default()
    return _FONT


def draw_detections_unicode(frame_bgr, boxes, names, box_color=BOX_COLOR):
    """Draw bounding boxes + Unicode-safe class/confidence labels on a frame."""
    if boxes is None or len(boxes) == 0:
        return frame_bgr

    xyxy_list = []
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2)
        xyxy_list.append((x1, y1, names[int(box.cls)], float(box.conf)))

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = get_font()

    for x1, y1, name, conf in xyxy_list:
        text = f"{name} {conf * 100:.1f}%"
        text_bbox = draw.textbbox((x1, y1), text, font=font)
        pad = 3
        ty1 = max(text_bbox[1] - pad, 0)
        draw.rectangle(
            [text_bbox[0] - pad, ty1, text_bbox[2] + pad, text_bbox[3] + pad],
            fill=(0, 0, 0),
        )
        draw.text((x1, y1), text, font=font, fill=(box_color[2], box_color[1], box_color[0]))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # Force webcam hardware to capture at 1080p HD if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        print("❌ Could not open camera. Check CAMERA_INDEX or camera permissions.")
        return

    # Create a resizable window and set an initial size
    window_name = "Card Detector"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    print("📷 Live detection running. Drag window borders to resize. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        results = model(frame, conf=CONFIDENCE_THRESHOLD, imgsz=INFERENCE_SIZE, verbose=False)[0]

        # Draw boxes + labels with Unicode-safe text rendering
        annotated = draw_detections_unicode(frame, results.boxes, model.names)

        if results.boxes:
            print("Detected:")
            for box in results.boxes:
                name = model.names[int(box.cls)]
                confidence_pct = float(box.conf) * 100
                print(f"  {name}: {confidence_pct:.1f}% confident")

        cv2.imshow(window_name, annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()