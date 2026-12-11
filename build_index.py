"""
Two-stage, step C: embed your 577 reference card images (plus augmented
copies that mimic webcam glare/blur/tilt) and save them as a search index.

REF_DIR: one clean image per card, e.g. the images from your card database.
The file name (without extension) is used as the card name.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

from card_embed import embed

REF_DIR = Path(r"D:\PokemonvJ\makedat\Decks")   # <-- change to your card image folder
OUT = Path(r"D:\PokemonvJ\card_index.npz")
N_AUG = 8                                         # augmented copies per card

aug = T.Compose([
    T.RandomPerspective(distortion_scale=0.2, p=0.8),
    T.RandomRotation(8),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.03),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.5, 2.5))], p=0.5),
])


def main():
    files = sorted(p for p in REF_DIR.iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    print(f"{len(files)} reference images")

    vecs, labels = [], []
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        batch = [img] + [aug(img) for _ in range(N_AUG)]
        e = embed(batch)
        vecs.append(e)
        labels += [f.stem] * len(batch)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")

    np.savez(OUT, emb=np.concatenate(vecs), labels=np.array(labels))
    print("Saved", OUT)


if __name__ == "__main__":
    main()
