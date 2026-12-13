"""
End-to-end tests: synthetic images -> split -> train -> evaluate -> predict.
They use a tiny CNN and 64x64 images so they run on CPU in seconds.
"""

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from src.data.dataset import build_dataloaders
from src.data.preprocessing import split_dataset
from src.models.cnn import build_model
from src.training.trainer import Trainer
from src.utils.evaluate import evaluate
from src.utils.inference import build_inference_transform, load_checkpoint, predict_image

CLASSES = ["AMERICAN GOLDFINCH", "BARN OWL", "FLAMINGO"]
COLOURS = [(0, 220, 255), (40, 90, 160), (180, 105, 255)]  # BGR


def _make_raw(root: Path, per_class: int = 20) -> None:
    rng = np.random.default_rng(0)
    for cls, col in zip(CLASSES, COLOURS):
        d = root / cls
        d.mkdir(parents=True)
        for k in range(per_class):
            img = (rng.random((80, 80, 3)) * 60).astype(np.uint8)
            cv2.circle(img, (int(rng.integers(25, 55)), int(rng.integers(25, 55))), 20, col, -1)
            cv2.imwrite(str(d / f"{k:03d}.jpg"), img)


@pytest.fixture
def cfg(tmp_path):
    with open("configs/config.yaml") as f:
        c = yaml.safe_load(f)
    c["data"].update(raw_dir=str(tmp_path / "raw"), splits_dir=str(tmp_path / "splits"),
                     image_size=[64, 64], num_workers=0, pin_memory=False,
                     species_classes=CLASSES)
    c["model"].update(architecture="custom_cnn", pretrained=False, num_classes=len(CLASSES))
    c["training"].update(epochs=2, batch_size=8, warmup_epochs=0, mixed_precision=False)
    c["logging"].update(checkpoint_dir=str(tmp_path / "ckpt"), results_dir=str(tmp_path / "res"),
                        tensorboard_dir=str(tmp_path / "res/tb"))
    _make_raw(tmp_path / "raw")
    return c


def test_splits_are_disjoint(cfg):
    stats = split_dataset(cfg["data"]["raw_dir"], cfg["data"]["splits_dir"], seed=42)
    root = Path(cfg["data"]["splits_dir"])
    files = {s: {p.relative_to(root / s) for p in (root / s).rglob("*.jpg")}
             for s in ("train", "val", "test")}
    assert not files["train"] & files["val"]
    assert not files["train"] & files["test"]
    assert not files["val"] & files["test"]
    # every class lands in every split
    for s in ("train", "val", "test"):
        assert set(stats[s]) == set(CLASSES) and min(stats[s].values()) > 0


def test_loaders_never_share_images(cfg):
    """Regression test for the data-leakage bug (all splits read data/raw)."""
    train, val, test = build_dataloaders(cfg)
    paths = [{str(p) for p, _ in dl.dataset.samples} for dl in (train, val, test)]
    assert not paths[0] & paths[1] and not paths[0] & paths[2] and not paths[1] & paths[2]
    assert len(train.dataset) > len(val.dataset) > 0 and len(test.dataset) > 0


def test_empty_frame_filter_is_off_by_default(cfg):
    # Uniform-looking images must not be dropped unless explicitly requested.
    stats = split_dataset(cfg["data"]["raw_dir"], cfg["data"]["splits_dir"], seed=1)
    total = sum(sum(v.values()) for v in stats.values())
    assert total == 20 * len(CLASSES)


def test_train_evaluate_predict_end_to_end(cfg):
    torch.manual_seed(0)
    device = torch.device("cpu")
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    model = build_model(copy.deepcopy(cfg))
    trainer = Trainer(model, cfg, train_loader, val_loader, device)
    trainer.fit()
    assert trainer.best_ckpt_path is not None and trainer.best_ckpt_path.exists()

    metrics = evaluate(model, test_loader, device, train_loader.dataset.classes,
                       results_dir=cfg["logging"]["results_dir"])
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["confusion_matrix"].shape == (len(CLASSES), len(CLASSES))
    assert (Path(cfg["logging"]["results_dir"]) / "confusion_matrix.png").exists()

    loaded, ckpt_cfg = load_checkpoint(str(trainer.best_ckpt_path), device)
    transform = build_inference_transform(ckpt_cfg["data"]["image_size"])
    img = next(Path(cfg["data"]["splits_dir"], "test").rglob("*.jpg"))
    result = predict_image(loaded, str(img), transform, sorted(CLASSES), device, top_k=3)
    probs = [p["confidence"] for p in result["predictions"]]
    assert len(probs) == 3 and abs(sum(probs) - 1.0) < 1e-4
    assert result["predictions"][0]["species"] in CLASSES
