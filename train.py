"""
Train and evaluate the wildlife species classifier.

Usage:
    python train.py                      # uses configs/config.yaml
    python train.py --config my.yaml --epochs 10

Expects images in data/raw/<SPECIES>/<image>.jpg. Train/val/test splits are
created in data/splits/ on the first run.
"""

import argparse
import random
import shutil

import numpy as np
import torch
import yaml

from src.data.dataset import build_dataloaders
from src.models.cnn import build_model
from src.training.trainer import Trainer
from src.utils.evaluate import evaluate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the wildlife classifier")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    set_seed(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    class_names = train_loader.dataset.classes
    print(f"Classes: {class_names}")
    print(f"Images: train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  "
          f"test={len(test_loader.dataset)}")

    model = build_model(cfg)
    trainer = Trainer(model, cfg, train_loader, val_loader, device)
    trainer.fit()

    # Evaluate the BEST checkpoint (not the last epoch) on the held-out test set.
    best = torch.load(trainer.best_ckpt_path, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    evaluate(model, test_loader, device, class_names,
             results_dir=cfg["logging"]["results_dir"])

    best_path = f"{cfg['logging']['checkpoint_dir']}/best.pt"
    shutil.copy(trainer.best_ckpt_path, best_path)
    print(f"Best checkpoint copied to {best_path}  (used by app.py and predict.py)")


if __name__ == "__main__":
    main()
