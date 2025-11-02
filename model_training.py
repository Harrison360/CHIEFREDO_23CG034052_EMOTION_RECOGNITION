# modeltraining.py
"""
Build/download pretrained emotion model (DeepFace Emotion) and save to disk.
Usage:
  # Build and save model
  python modeltraining.py --save

  # Test model on an image
  python modeltraining.py --test path/to/image.jpg

Outputs:
  - face_emotionModel.h5  (Keras HDF5 file)
"""

import os
import argparse
from deepface import DeepFace
from tensorflow.keras.models import load_model

MODEL_FILENAME = "face_emotionModel.h5"

def build_and_save():
    if os.path.exists(MODEL_FILENAME):
        print(f"{MODEL_FILENAME} already exists. Delete it if you want to rebuild.")
        return

    print("Downloading/building DeepFace 'Emotion' model (may take a minute)...")
    model = DeepFace.build_model("Emotion")  # returns a Keras model
    model.save(MODEL_FILENAME)
    print(f"Saved model to {MODEL_FILENAME}")

def test_on_image(img_path):
    if not os.path.exists(MODEL_FILENAME):
        raise SystemExit(f"Model file {MODEL_FILENAME} not found. Run with --save first.")

    print("Using DeepFace.analyze to detect emotion (handles face detection + preprocessing)...")
    res = DeepFace.analyze(img_path, actions=["emotion"])

    # DeepFace.analyze returns a dict or list depending on version; normalize:
    if isinstance(res, list):
        res = res[0]

    dominant = res.get("dominant_emotion", None)
    if not dominant:
        # fallback: DeepFace returns 'emotion' dict with scores
        emotions = res.get("emotion", {})
        if emotions:
            dominant = max(emotions, key=emotions.get)

    print(f"Image: {img_path}  --> dominant emotion: {dominant}")
    return dominant

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Download/build and save the pretrained model")
    parser.add_argument("--test", type=str, help="Path to test image")
    args = parser.parse_args()

    if args.save:
        build_and_save()
    if args.test:
        test_on_image(args.test)
    if not (args.save or args.test):
        parser.print_help()

