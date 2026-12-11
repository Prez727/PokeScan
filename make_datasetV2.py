"""
Two-stage, step A: build a one-class ("card") copy of your synthetic dataset.
Images are hard-linked (no extra disk space); labels get class id 0.
"""
import os
import shutil
from pathlib import Path

SRC = Path(r"D:\PokemonvJ\synthetic_dataset")
DST = Path(r"D:\PokemonvJ\datasetV2")


def main():
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

        for img in (SRC / "images" / split).iterdir():
            dst = DST / "images" / split / img.name
            if dst.exists():
                continue
            try:
                os.link(img, dst)
            except OSError:
                shutil.copy2(img, dst)

        for lbl in (SRC / "labels" / split).glob("*.txt"):
            out = []
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if parts:
                    out.append("0 " + " ".join(parts[1:]))
            (DST / "labels" / split / lbl.name).write_text(
                "\n".join(out) + ("\n" if out else "")
            )

    (DST / "data.yaml").write_text(
        f"path: {DST.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: card\n"
    )
    print("Done ->", DST / "data.yaml")


if __name__ == "__main__":
    main()
