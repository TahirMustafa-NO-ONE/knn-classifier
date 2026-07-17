# Iris Species Classification with K-Nearest Neighbors

A Python script that trains and evaluates a K-Nearest Neighbors (KNN) classifier on the classic Iris flower dataset, including data visualization, hyperparameter tuning, and a from-scratch KNN implementation for comparison.

## Overview

This script:

1. Loads the Iris dataset from a local CSV file (`Iris.csv`)
2. Cleans and reformats the data to match standard `sklearn` conventions
3. Visualizes feature relationships with a pairplot
4. Trains a KNN classifier (`k=5`) on standardized features
5. Evaluates the model with accuracy, a classification report, and a confusion matrix
6. Sweeps `k` from 1 to 20 to find the best-performing value
7. Retrains and re-evaluates the model using the best `k`
8. Includes a manual, dependency-free implementation of the KNN algorithm for reference

## Requirements

- Python 3.7+
- Dependencies:
  ```
  pandas
  numpy
  matplotlib
  seaborn
  scikit-learn
  ```

Install them with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Data

The script expects a file named `Iris.csv` in the same directory, with the following columns:

| Column | Description |
|---|---|
| `Id` | Row identifier (dropped during processing) |
| `SepalLengthCm` | Sepal length in centimeters |
| `SepalWidthCm` | Sepal width in centimeters |
| `PetalLengthCm` | Petal length in centimeters |
| `PetalWidthCm` | Petal width in centimeters |
| `Species` | Class label (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) |

This matches the format of the popular [Kaggle Iris dataset](https://www.kaggle.com/datasets/uciml/iris).

## Usage

Place `Iris.csv` in the working directory, then run:

```bash
python iris_knn.py
```

The script will:
- Display a pairplot of the four features, colored by species
- Print accuracy and a classification report for the initial model (`k=5`)
- Display a confusion matrix heatmap
- Print the best `k` value found (out of 1–20) along with its accuracy
- Print a final classification report using the best `k`
- Print a single prediction from the custom `knn_predict` function

## How It Works

### 1. Data Preparation
- Column names are renamed to match `sklearn`'s standard Iris feature naming (e.g., `sepal length (cm)`).
- String species labels are mapped to numeric labels (`0`, `1`, `2`) and stored alongside a human-readable `species_name` column.

### 2. Train/Test Split & Scaling
- Data is split 80/20 into training and test sets, stratified by species.
- Features are standardized using `StandardScaler` (fit on training data only, then applied to both sets).

### 3. Model Training & Evaluation
- A `KNeighborsClassifier` is trained with `n_neighbors=5`.
- Performance is reported via accuracy score, a per-class classification report, and a confusion matrix.

### 4. Hyperparameter Search
- The script loops over `k = 1` to `20`, evaluating test accuracy for each, and identifies the best-performing `k`.
- A plot of accuracy vs. `k` is displayed to visualize the trend.

### 5. Custom KNN Implementation
- `euclidean_distance` and `knn_predict` implement K-Nearest Neighbors from scratch using only NumPy, for educational comparison against the `sklearn` model.

## Notes

- The pairplot and accuracy-vs-`k` plot windows will pause script execution (via `plt.show()`) until closed, depending on your environment/backend.
- The final print statement compares a prediction for `X_test_scaled[0]` against `y_test[25]`, which are different samples — this is likely a bug in the original script if a matched actual/predicted pair was intended (it should probably reference `y_test[0]`).

## License

No license specified — add one if you plan to share or reuse this code.