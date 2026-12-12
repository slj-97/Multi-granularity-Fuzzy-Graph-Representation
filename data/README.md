# Dermatology data

The experiments use `dermatology.data` from the UCI Machine Learning Repository:

- Dataset: https://archive.ics.uci.edu/dataset/33/dermatology
- DOI: https://doi.org/10.24432/C5FK5P
- Citation: Ilter, N. and Guvenir, H. (1998). Dermatology [Dataset]. UCI Machine Learning Repository.
- License stated by UCI: Creative Commons Attribution 4.0 International (CC BY 4.0).

The unprocessed file contains 366 observations, 34 features and a class label.
Missing feature values are represented by `?`. The loader performs feature-wise
median imputation before min-max scaling; it does not drop observations.
The input SHA-256 is recorded in `results/environment.json`.
