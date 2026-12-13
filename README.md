# 🐾 Wildlife Species Identification Using Deep Learning

[![CI](https://github.com/keshav2811/wildlife-species-id/actions/workflows/ci.yml/badge.svg)](https://github.com/keshav2811/wildlife-species-id/actions/workflows/ci.yml)

A PyTorch image classifier that identifies bird and wildlife species from photos. It fine-tunes a pretrained **ResNet50** (EfficientNet-B3, ViT-B/16 and a small custom CNN are also supported), with **Albumentations** augmentation, a reusable training pipeline, test-set evaluation with a confusion matrix, a command-line predictor and a **Streamlit** app.

## 📌 Species

The current configuration (`configs/config.yaml`) trains on 6 classes:

American Goldfinch · Barn Owl · Carmine Bee-eater · Downy Woodpecker · Emperor Penguin · Flamingo

Add species by adding folders under `data/raw/` and listing them in `species_classes`.

## ⚠️ Important fix: data leakage

Earlier versions built the **train, validation and test loaders from the same `data/raw` folder**, so the model was validated and tested on the very images it trained on. That is why a checkpoint reported **100% validation accuracy after one epoch**: the number measured memorisation, not generalisation.

The loaders now read from separate `data/splits/{train,val,test}` folders (created automatically on the first run), check that no image appears in more than one split, and the test set is used once, after training, on the best checkpoint. **Retrain to get real accuracy figures.**

Other fixes in the same update:
- `train.py` entry point added (the repo had a `Trainer` class but no script that ran it).
- `predict.py` takes an image or folder on the command line (it had a hard-coded Windows path).
- `app.py` and `predict.py` load `checkpoints/best.pt` and read class names from the checkpoint, so they always match the model.
- The camera-trap "empty frame" filter is now **off by default** and reports what it drops. On curated photos it can remove legitimate low-contrast images (a penguin on snow) or even a whole class.
- `evaluate.py` no longer crashes when a class is missing from a small test set.
- The trainer always saves a checkpoint after the first epoch (before, a run whose validation accuracy stayed at 0% saved nothing and `train.py` crashed), and uses the current `torch.amp` API.
- `requirements.txt` is now correctly named and lists the real dependencies. Duplicate README, `__pycache__` files and model checkpoints are no longer committed (`.gitignore`).

## 🧠 Model

| Part | Details |
|---|---|
| Backbone | ResNet50 pretrained on ImageNet (configurable) |
| Head | Dropout (0.3) → Linear(num_classes) |
| Augmentation | random resized crop, flip, rotation, brightness/contrast, hue/saturation, noise, blur, fog, coarse dropout |
| Training | AdamW, cosine LR with warm-up, mixed precision on GPU, gradient clipping, early stopping |
| Class imbalance | weighted random sampler |
| Evaluation | accuracy, per-class precision / recall / F1, confusion matrix |

## 📂 Project structure

```text
wildlife-species-id/
├── app.py                  # Streamlit app
├── predict.py              # CLI: python predict.py image_or_folder
├── train.py                # train + evaluate on the held-out test set
├── configs/config.yaml     # data, augmentation, model and training settings
├── src/
│   ├── data/
│   │   ├── dataset.py      # Dataset, transforms, train/val/test loaders
│   │   └── preprocessing.py# creates data/splits from data/raw
│   ├── models/cnn.py       # ResNet50 / EfficientNet / ViT / custom CNN
│   ├── training/trainer.py # training loop, checkpoints, early stopping
│   └── utils/
│       ├── evaluate.py     # report, confusion matrix, Grad-CAM
│       └── inference.py    # prediction helpers
├── tests/                  # unit + end-to-end tests
├── .github/workflows/ci.yml
└── requirements.txt
```

## 🚀 Getting started

```bash
git clone https://github.com/keshav2811/wildlife-species-id.git
cd wildlife-species-id
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

**1. Add data** as one folder per species:

```text
data/raw/AMERICAN GOLDFINCH/001.jpg
data/raw/BARN OWL/001.jpg
...
```

**2. Train and evaluate**

```bash
python train.py              # or: python train.py --epochs 10
```

This creates `data/splits/` (70 / 15 / 15), trains, prints the test-set report, saves `results/confusion_matrix.png` and copies the best model to `checkpoints/best.pt`.

**3. Predict**

```bash
python predict.py path/to/bird.jpg
python predict.py path/to/folder
```

**4. Run the app**

```bash
streamlit run app.py
```

**5. Run the tests**

```bash
pytest -v
```

`tests/test_model.py` checks every architecture. `tests/test_pipeline.py` runs the **whole pipeline end to end** on a small synthetic dataset (split → train → evaluate → predict) and includes a regression test that train, validation and test never share an image. GitHub Actions runs all of it on every push.

## 📊 Results

Measured on Kaggle (Tesla T4) with the leak-free pipeline: `python train.py --epochs 15`, on the 6-species [Bird Species dataset](https://www.kaggle.com/datasets/rahmasleam/bird-speciees-dataset) (811 images).

| Metric (held-out test set) | Value |
|---|---|
| Test accuracy | **100%** (128 / 128 images) |
| Macro F1 | **1.000** (every class 1.000 precision and recall) |
| Best validation accuracy | 99.15% (118 images) |
| Epochs | 11 (early stopping, patience 10, max 15) |
| Split | 565 train / 118 val / 128 test, stratified by species |

**Leakage check:** an MD5 hash of every split file found **0 identical images across train, val and test**, so the score is not caused by copied images. The six species look very different from one another and the backbone is an ImageNet-pretrained ResNet-50, which is why the task is this easy. Harder data (camera-trap frames, similar-looking species) would score lower.

## 🔮 Future enhancements

- More species, and a confidence threshold that returns "unknown" for species outside the training set.
- Grad-CAM heatmaps in the Streamlit app.
- Real camera-trap data (night/IR images, empty frames) and YOLO-based animal detection before classification.

## ⚠️ Disclaimer

Developed for educational and research purposes. Predictions depend on image quality and on how well the training data covers each species.

## 👨‍💻 Author

**Keshav Kumar**, M.Tech in Artificial Intelligence & Machine Learning
GitHub: [@keshav2811](https://github.com/keshav2811)
