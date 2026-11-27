# Activity recognition for wheat harvest vehicles from GPS tracks and satellite imagery

Code for the 2026 ASABE Annual International Meeting paper "A Practical Machine Learning Framework for Field
Operation Analysis Using GPS Tracks and Satellite Imagery" (Khimesara, Basir, and Zhang; ASABE Paper No. 2601644).

## Data

The GPS tracks and labels are the public Combine Kart Truck GPS Data Archive (Zhang and Krogmeier, 2021),
https://doi.org/10.4231/XBG9-P763. Download it and place the 2014 `.mat` files in `data/raw/`. No data, images or
trained models are stored in this repository.

## Setup

```
conda env create -f environment.yml
conda activate harvest_intel
```

## Main steps (run from this folder)

| Step | Script | Output |
|---|---|---|
| Load the 2014 tracks | `scripts/01_load_and_preprocess.py` | `data/processed/df_full.pkl` |
| 60-s window features (30-s stride) | `scripts/01b_build_features.py` | `data/processed/activity_features.csv` |
| Satellite image per window | `scripts/02_generate_images.py` | `data/images/` |
| Image features (frozen ResNet-18) | `scripts/17_extract_imagenet_features.py` | `data/processed/` |
| Activity recognition, four architectures, five folds | `scripts/08_train_multiarch.py --kfold 5 --seeds 3` | `outputs/metrics/` |
| Vehicle coordination model (pairing and dual activity) | `scripts/10_train_simultaneous_detector.py` | `outputs/metrics/`, `outputs/checkpoints/` |
| In-field/off-field image classifier | `scripts/05b_train_infield_image.py` | `outputs/metrics/` |

`run_pipeline.sh` runs the main steps in order.

## Checks used for the paper

`paper_checks/paper_facts_from_code.py` rebuilds the 1,677 sequences, the simple reference accuracies and the
rule-based comparison reported in the paper. `paper_checks/pairing_test_predictions.py` rebuilds the test
predictions of the pairing model from its saved weights.
