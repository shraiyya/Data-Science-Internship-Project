# Internship data classification and visualization

Cloud Counselage internship work combining a tabular binary classifier, exploratory plots, and delivery documentation.

## Project scope

The classifier uses academic and communication features with a random forest and prints F1. This is an educational experiment, not a validated selection system.

## Repository guide

- [Classification model](Classification%20model)
- [DS_DATESET.csv](DS_DATESET.csv)
- [documents](documents)

## Technical design

The notebook loads data, prepares features, fits models, and inspects evaluation outputs. Processing runs in the notebook kernel.

## Technology

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Setup and usage

The scripts accept the dataset path as their first argument. The notebook retains a /content/DS_DATESET.csv path. Use only data you are authorized to process.

Start with [documents/best_classifier.ipynb](documents/best_classifier.ipynb).

Use an isolated Python environment and Jupyter. Inspect imports, install the selected notebook dependencies, then run cells in order. A fully pinned historical environment is not supplied.

```sh
python3 "Classification model/Shreya_Pawaskar.py" DS_DATESET.csv
python3 "Classification model/Visualization.py" DS_DATESET.csv
```

## Results and limitations

The classifier uses academic and communication features with a random forest and prints F1. This is an educational experiment, not a validated selection system.

## Next improvements

- Record a reproducible environment and verification steps for the selected artifact.
- Keep historical results distinct from newly measured outcomes.

## Attribution and reuse

This repository preserves historical coursework or project material. Third-party datasets, course material, and libraries retain their original terms. No new project-wide license is asserted.

[Historical project notes](HISTORICAL_README.md) retain the earlier description and credits.
