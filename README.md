# Wholesale Grocery: Unsupervised Learning

Customer segmentation of wholesale grocery clients using unsupervised machine learning. The notebook compares K-Means, Hierarchical (Agglomerative) clustering, and DBSCAN on annual spending data, and uses PCA to visualize the segments.

## Dataset

`Wholesale_Data.csv` — 440 wholesale customers, each described by:

| Column | Description |
|--------|-------------|
| `Channel` | Customer channel (categorical) |
| `Region` | Customer region (categorical) |
| `Fresh` | Annual spending on fresh products |
| `Milk` | Annual spending on milk products |
| `Grocery` | Annual spending on grocery products |
| `Frozen` | Annual spending on frozen products |
| `Detergents_Paper` | Annual spending on detergents and paper products |
| `Delicassen` | Annual spending on delicatessen products |

The dataset has no missing values and no duplicate rows. It is not included in this repo, so place `Wholesale_Data.csv` next to the notebook before running it.

## What's Inside

| File | Description |
|------|-------------|
| `unsup (1).ipynb` | Full workflow: data checks, clustering, and visualization |

## Methods

1. **Data checks**: columns, dtypes, null values, duplicates
2. **Feature selection**: the six spending columns (`Channel` and `Region` are dropped)
3. **K-Means**: elbow method (k = 1–10) to pick k, then k = 6 segments stored in a `segment` column
4. **Hierarchical clustering**: Agglomerative clustering with 2 clusters, plus a Ward-linkage dendrogram
5. **DBSCAN**: `eps=0.9`, `min_samples=15`. On the unscaled data every point is labeled noise (0 clusters), so the parameters need tuning or the features need scaling.
6. **PCA**: reduces the data to 2 components (about 86% of variance kept) to plot the K-Means segments

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn (KMeans, AgglomerativeClustering, DBSCAN, PCA, StandardScaler)
- SciPy (hierarchical linkage and dendrogram)
- matplotlib
- Jupyter Notebook

## Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/dineshjr6/Wholesale-grocery-unsupervised.git
cd Wholesale-grocery-unsupervised

# 2. Install dependencies
pip install numpy pandas scikit-learn scipy matplotlib jupyter

# 3. Add Wholesale_Data.csv to the project folder

# 4. Launch the notebook
jupyter notebook "unsup (1).ipynb"
```

## Possible Improvements

- Scale features with `StandardScaler` (already imported) before clustering
- Re-tune DBSCAN parameters after scaling
- Compare clusters using silhouette scores
- Profile each segment by average spend per product category

## Author

**Dineshwaran J R** — AI developer, Chennai, India
GitHub: [@dineshjr6](https://github.com/dineshjr6)
