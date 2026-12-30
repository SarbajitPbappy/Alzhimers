# Quantum-Inspired Hybrid DenseNet for MRI-Based Alzheimer's Disease Classification

Code for the manuscript *"A Quantum-Inspired Hybrid DenseNet Framework with Imbalance-Aware Learning for MRI-Based Alzheimer's Disease Classification"* (**Accepted in PLoS ONE** **DOI:** 10.1371/journal.pone.0364594).

The model is a DenseNet201 backbone followed by a small **quantum-inspired layer**. The layer is a classical, data re-uploading style layer written in TensorFlow/Keras operations (cosine encodings, trainable rotations, entanglement-like mixing). It does not need a quantum computer or any quantum package. The task is 4-class classification of OASIS brain MRI slices: Non Demented, Very mild, Mild, and Moderate Dementia.

> **Please read the results section before using any number from this repository.** The ~99 % figures come from slice-level splits. When the split is made by patient, accuracy is much lower.

## Repository layout

```
notebooks/
  01_ablation_densenet201_qi_layer.ipynb          four training recipes (D1-D4) on one split
  02_five_fold_cv_and_xai.ipynb                   5-fold CV for the chosen recipe, plots, Grad-CAM++
  03_subject_wise_leakage_audit.ipynb             patient-wise (leakage-free) evaluation
  04_cross_dataset_check_augmented_alzheimer.ipynb  second Kaggle dataset (see caveat below)
  archive/legacy_wgan_gp_and_early_pipelines.ipynb  earlier work, fully commented out
src/
  wgan_gp_synthetic_moderate.py                   WGAN-GP that makes synthetic Moderate Dementia slices
DATA.md                                           data sources and folder layout
requirements.txt
```

The notebooks were run on Kaggle (GPU) and are shared with their saved outputs.

## Method in brief

1. **Preprocessing** (per slice, 224x224): non-local-means denoising with an intensity-adaptive strength, then CLAHE (clip limit 2.0, 8x8 tiles), then a 3x3 Laplacian sharpening kernel. This is called QIMBE / EMBE in some notebooks.
2. **Class imbalance**: the Moderate Dementia class has 488 real slices. A WGAN-GP (`src/`) generates synthetic slices to bring that class to about 5,000, and notebooks 01 and 02 then use 5,000 slices per class. Notebook 03 uses balanced class weights, and notebook 04 uses balanced class weights with focal loss (gamma 2.0). Notebook 01 also tries label smoothing in some recipes.
3. **Model**: DenseNet201 (ImageNet weights) -> two 512-unit dense blocks (ELU, BatchNorm, dropout 0.3) -> 8-unit tanh "angle bridge" scaled by pi -> quantum-inspired layer (8 qubits, 3 layers) -> softmax.
4. **Training recipe selected in notebook 01**: `D1_LLRD`, a low backbone learning rate (1e-5) with gradient clipping (clipnorm 1.0).

## Results (from the saved notebook outputs)

| Notebook | Evaluation | Accuracy | Macro F1 | MCC | AUC |
|---|---|---|---|---|---|
| 01 | `D1_LLRD`, one stratified 70/15/15 **slice-level** split, 3,000 test slices | 99.57 % | 0.9957 | 0.9942 | 0.9997 |
| 02 | 5-fold stratified CV, **slice-level**, 20,000 slices | 99.32 % +/- 0.51 (95 % CI 98.88-99.76) | 0.9932 | 0.9909 | 0.9994 |
| 03 | 2-fold CV, **patient-wise**, 23,076 slices from 347 patients | 67.49 % +/- 1.64 | 0.5209 | 0.5273 | 0.7751 |
| 04 | random **image-level** split of the augmented Kaggle dataset, 5,098 test images | 99.35 % | 0.9940 | 0.9913 | 0.9999 |

How to read this:

* **Slices from the same patient are near-duplicates.** In notebooks 01 and 02 they can fall in both train and test, which inflates the scores. Notebook 03 groups slices by OASIS subject ID and shows what happens without that leak.
* **Synthetic images.** In the 20,000-slice set, Moderate Dementia is mostly synthetic (the generator config adds 4,512 synthetic slices to 488 real ones). Notebook 03 is written to keep synthetic images out of its test sets; notebooks 01 and 02 do not make that separation.
* **Notebook 04 is not independent external validation.** The saved output shows the code fell back to the whole augmented dataset folder (33,984 images) instead of an original-only subset, and the split is random at image level. See the note at the top of that notebook.
* There are only 2 real Moderate Dementia patients in the data, so the Moderate Dementia class cannot be evaluated reliably at patient level.

## Before you run

The notebooks have **hard-coded Kaggle paths**. Edit these first:

| Variable | Notebooks | Points to |
|---|---|---|
| `RAW_ROOT`, `DRIVE_ROOT`, `root_dir` | 03, archive / `src` | OASIS Kaggle derivative `.../ninadaithal/imagesoasis/Data` |
| `PREP_DIR`, `PREP_ROOT` | 01, 02, 03 | preprocessed slices (`preprocessed_v4`), created from the OASIS data by the preprocessing code |
| `SYNTH_DIR` | 03, `src` | folder of generated synthetic Moderate Dementia slices |
| `DATASET_ROOT` | 04 | `.../uraninjo/augmented-alzheimer-mri-dataset/...` |

Order of work: get the data (see `DATA.md`) -> run `src/wgan_gp_synthetic_moderate.py` -> preprocess (cells in notebook 01 and 03) -> run notebooks 01, 02, 03.

```bash
pip install -r requirements.txt
```

## Reproducibility notes

* Seeds: 45 in notebooks 01 and 02 (one cell in 01 sets 42), 42 in notebook 04 and the GAN script.
* In the saved run of notebook 03, one fold took about 55 minutes on a Kaggle P100 (early stopping after 11 epochs, 40 allowed).
* `src/wgan_gp_synthetic_moderate.py` was un-commented from the archive notebook without changes and has not been re-run since extraction.
* Package versions other than TensorFlow 2.19.0 were not recorded.

## Data

Only public datasets are used. Sources and licenses are in `DATA.md`. Please follow the OASIS data use terms and each Kaggle dataset's license.

## Citation

Please cite the paper once it is published. Citation details will be added here.

## License

MIT (see `LICENSE`).
