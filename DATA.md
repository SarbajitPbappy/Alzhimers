# Data sources

No images are stored in this repository. All data come from public sources.

| Data | Where | Used in |
|---|---|---|
| OASIS MRI (original source) | https://sites.wustl.edu/oasisbrains/ (also https://www.nitrc.org/projects/oasis/). Marcus et al. 2007, doi:10.1162/jocn.2007.19.9.1498 | background for the Kaggle derivative below |
| OASIS slice images (Kaggle derivative, 4 classes, 86,437 slices) | https://www.kaggle.com/datasets/ninadaithal/imagesoasis | notebooks 01-03, WGAN-GP script |
| Augmented Alzheimer MRI Dataset (Kaggle) | https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset | notebook 04 only |

Classes: `Non Demented`, `Very mild Dementia`, `Mild Dementia`, `Moderate Dementia`.

## Data created by this code

| Item | How it is made | Where it is saved |
|---|---|---|
| Preprocessed slices (`preprocessed_v4`) | Non-local-means denoising, then CLAHE, then Laplacian sharpening, 224x224 PNG; 5,000 slices per class | Kaggle working folder when you run the notebooks |
| Synthetic Moderate Dementia slices | `src/wgan_gp_synthetic_moderate.py` (the generator config targets 4,512 synthetic slices to add to the 488 real ones) | `Moderate Dementia Synthetic/` in the Kaggle working folder |
| Train / validation / test lists | Written as CSV / pickle files by notebooks 02 and 03 | Kaggle working folder |

These derived files are not committed here. If you publish them, deposit them in a repository with a DOI (for example Zenodo) and add the link here and to the paper's Data Availability statement.

## Expected folder layout

```
Data/                       # OASIS Kaggle derivative
  Non Demented/  Very mild Dementia/  Mild Dementia/  Moderate Dementia/
preprocessed_v4/            # created by the preprocessing step
  Non Demented/  Very mild Dementia/  Mild Dementia/  Moderate Dementia/
```

## Patient IDs

OASIS slice file names start with the subject ID (`OAS1_xxxx_...`). Notebook 03 parses these IDs to keep each patient in one split only.
