from ultralytics import YOLO

def main():
    model = YOLO("yolo26s.pt")
    model.train(
        data=r"D:\PokemonvJ\card_only_dataset\data.yaml",
        epochs=40,
        imgsz=960,
        batch=8,
        workers=4,
        device=0,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        degrees=0,
        mosaic=0.5,
        close_mosaic=10,
        project=r"D:\PokemonvJ\runs",
        name="card_only",
    )

if __name__ == "__main__":
    main()