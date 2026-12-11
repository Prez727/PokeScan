# PokeScan: on-phone Pokémon card scanner

Live camera scan that runs fully on the phone (no internet, no server):

1. `detector.onnx` finds each card (your one-class YOLO).
2. `embedder.onnx` (DINOv2-small) turns each card crop into a vector.
3. The vector is matched against `index.bin` (your 577 reference cards).
4. A small tracker averages the last 6 frames per card, so one blurry frame does not flip the name.

Two sliders at the bottom of the screen:

* **Detection confidence**: lower finds more cards (and more false boxes).
* **Match threshold**: minimum similarity to show a name. Below it the box says `?` and the list
  shows the best guess. This is `MIN_SIM` from `live_detectV2.py`.

## Setup (one time)

1. **Make the two model files on your PC** (they are too big to ship in this zip):

       cd PokeScan\tools
       python export_models.py

   Use the same environment you use for training (`pokemon-ml`). It converts your card detector
   (`best.pt` from the `card_only` run, found automatically) to `detector.onnx`, makes
   `embedder.onnx` (about 88 MB), and writes both to `app/src/main/assets`. Then it checks the
   embedder against your index. You want to see `Self-check OK`. If it says `MISMATCH`, stop and
   send me the output.

   * Detector not found: add `--weights "<path to best.pt>"`.
   * Reference cards not in `D:\PokemonvJ\makedat\Decks`: add `--refs "<folder>"`.
   * Index not at `D:\PokemonvJ\card_index.npz`: add `--npz "<file>"`.

2. **Open the `PokeScan` folder in Android Studio** (current version, with JDK 17 or newer) and let
   Gradle sync. The first sync downloads libraries, so you need internet.

3. **Run it on your phone**: enable Developer options and USB debugging, plug the phone in, pick it
   at the top of Android Studio, and press Run. Before running, open
   *Build > Select Build Variant* and choose **release** (noticeably faster than debug).

   To get an APK file instead: *Build > Build APK(s)*, then copy
   `app/build/outputs/apk/release/app-release.apk` to the phone and install it.

## Tuning

| Goal | Change |
|---|---|
| Faster | Detector input is 640 by default. Lower `ANALYSIS_WIDTH/HEIGHT` in `MainActivity.kt` (for example 1280x960). |
| Finds small or far cards | `python export_models.py --detector --weights <best.pt> --imgsz 960` (slower). |
| Fewer wrong names | Raise the match threshold slider, or rebuild the index with more augmented copies per card. |
| Re-train detector or rebuild index | Re-run `export_models.py` with `--detector` or `--index`, then rebuild the app. |

## Files

* `app/src/main/assets/` `index.bin`, `labels.txt` (included), `detector.onnx` and `embedder.onnx` (made by `export_models.py`)
* `app/src/main/java/com/pokescan/app/CardEngine.kt` the whole pipeline (detector, embedder, search, tracking)
* `MainActivity.kt` camera and sliders, `OverlayView.kt` boxes and labels
* `tools/export_models.py` makes and checks the model files
