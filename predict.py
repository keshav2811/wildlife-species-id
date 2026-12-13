"""
Predict the species in one image or every image in a folder.

Usage:
    python predict.py path/to/image.jpg
    python predict.py path/to/folder --top_k 3 --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path

import torch

from src.utils.inference import (
    build_inference_transform,
    load_checkpoint,
    predict_folder,
    predict_image,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wildlife species prediction")
    parser.add_argument("input", help="Image file or folder of images")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(args.checkpoint, device)
    # Class names come from the checkpoint, so they always match the model.
    class_names = sorted(cfg["data"]["species_classes"])
    transform = build_inference_transform(cfg["data"]["image_size"])

    path = Path(args.input)
    if path.is_dir():
        predict_folder(model, str(path), transform, class_names, device, args.top_k)
    else:
        result = predict_image(model, str(path), transform, class_names, device, args.top_k)
        print(path.name)
        for p in result["predictions"]:
            print(f"  #{p['rank']} {p['species']}: {p['confidence']:.2%}")

if __name__ == "__main__":
    main()
