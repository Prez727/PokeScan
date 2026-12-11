from ultralytics import YOLO

def main():
    model = YOLO(r"D:\PokemonvJ\runs\card_only\weights\last.pt")
    model.train(resume=True)

if __name__ == "__main__":
    main()