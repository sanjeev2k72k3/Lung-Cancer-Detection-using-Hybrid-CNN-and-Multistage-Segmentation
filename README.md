# Lung Cancer Detection using Hybrid CNN and Multistage Segmentation

End‑to‑end research playground for lung cancer detection on CT scans. The project contains two main notebooks:

1. `Preprocessing_Segmentation-Sanjeev.ipynb` – cleans slices, runs classical segmentation, extracts PCA features, and prepares data splits.
2. `U&V.ipynb` – trains a VGG16-based classifier (with auxiliary upsampling/segmentation blocks) using TensorFlow/Keras, complete with callbacks, metrics, and visualization utilities.

The notebooks were originally built in Google Colab but now live in a clean, shareable repository that can be run locally or in the cloud.

## Repository Layout

```
.
├─ Preprocessing_Segmentation-Sanjeev.ipynb
├─ U&V.ipynb
├─ Research paper.pdf
├─ requirements.txt
└─ README.md
```

## Getting Started

1. **Clone & create an environment**
   ```bash
   git clone <repo-url>
   cd lung-cancer-detection-using-hybrid-cnn-and-multistage-segmentation
   python -m venv .venv
   # Linux/macOS
   source .venv/bin/activate
   # Windows
   .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Launch Jupyter**
   ```bash
   jupyter lab Preprocessing_Segmentation-Sanjeev.ipynb
   ```

3. **Set dataset paths** inside the notebooks. By default, `U&V.ipynb` expects:
   - `train_dir = /content/drive/MyDrive/Data/train`
   - `test_dir = /content/drive/MyDrive/Data/new_test`

   Update these variables to point to your local directories (for example `data/train` and `data/test` inside the repo).

## Data Expectations

- CT images organized in class-specific folders (e.g., `data/train/adenocarcinoma/...`).
- Hold-out/validation folders mirroring the train structure.
- Preprocessing notebook assumes grayscale CT slices and uses OpenCV + scikit-image utilities for filtering, thresholding, and dimensionality reduction.

A copy of the accompanying research manuscript is included under `docs/Research paper.pdf` for scientific context.

## Reproducing the Experiments

1. Run the preprocessing notebook to generate cleaned datasets, PCA features, and serialized artifacts (saved via `pickle`/`joblib`).
2. Run the `U&V.ipynb` notebook to fine-tune the VGG16 classifier. Key sections include:
   - Custom data generators with augmentation.
   - Class-weight computation to offset any class imbalance.
   - Training callbacks (`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`).
   - Evaluation (accuracy, confusion matrix, ROC curves).

> Tip: If training on Colab, keep the Google Drive mount cells. When running locally, comment them out and point to your filesystem.

## Next Steps

- Convert recurring notebook cells into modular Python scripts for reproducibility.
- Track experiments with a tool such as Weights & Biases or TensorBoard logs stored under `logs/`.
- Add unit tests around helper functions once utilities have been extracted.

Feel free to open issues or pull requests as you expand the pipeline. Contributions are welcome!

