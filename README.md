# UMAP: Uniform Manifold Approximation and Projection

Term project for **CSC 4601: Theory of Machine Learning** at the Milwaukee School of Engineering (Fall 2026).

**Team:** Marco Nororis, Venkata Reddy Karri, Yuktha Koganti

## Overview

High-dimensional data is hard to look at. A handwritten digit stored as an 8 by 8 image already has 64 features, and there is no way to plot 64 axes at once. UMAP (McInnes, Healy and Melville, 2018) is an unsupervised dimensionality reduction method that maps data down to 2 or 3 dimensions while keeping similar points close together.

This project explains how UMAP works and tests it on the handwritten digits data set. The notebook:

- Compares UMAP against a linear baseline (PCA)
- Rebuilds UMAP's internal neighbor graph by hand and checks it against the fitted model
- Shows gradient descent shaping the layout, epoch by epoch
- Uses a fitted model to place new, unseen digits
- Compares PCA, t-SNE and UMAP on speed and embedding quality
- Explores the two main hyperparameters, `n_neighbors` and `min_dist`
- Measures how run time and memory grow with the size of the data

## Key results

| Result | Value |
| --- | --- |
| Variance kept by 2 PCA components | 28.5% |
| kNN test accuracy on 2-D PCA | 62.0% |
| kNN test accuracy on 2-D UMAP | 97.6% |
| kNN test accuracy on all 64 raw pixels | 98.4% |
| UMAP fit time on the digits | a few seconds |
| Trustworthiness, UMAP vs t-SNE | 0.988 vs 0.993 |
| Global structure, UMAP vs t-SNE (default settings) | 0.60 vs 0.82 |
| Training time growth above 8,000 points | UMAP about N^1.0, t-SNE about N^1.2 |
| Speedup over t-SNE at 16,000 points | about 7x |
| Graph size | about 22 edges per point at every size, so O(kN) memory |

With default settings and no labels, UMAP separated all 10 digits into distinct clusters. Just 2 UMAP coordinates kept nearly all the information a classifier needs.

## Data

We use the **Optical Recognition of Handwritten Digits** data set (Alpaydin and Kaynak, 1998). Each image is an 8 by 8 grid of pixels with values from 0 to 16, flattened into 64 features, with 10 classes (digits 0 to 9).

The notebook loads the 1,797-image copy that ships with scikit-learn (`sklearn.datasets.load_digits`), so **no download is needed**. The scaling experiment in Part 8 uses synthetic data generated with `make_classification`.

## Repository structure

```
.
├── UMAP_Term_Project.ipynb   # main notebook, runs top to bottom (start here)
├── UMAP_Term_Project.html    # exported copy of the main notebook with all outputs
├── UMAP.ipynb                # early exploration: hyperparameter sweeps, 1-D and 3-D embeddings
├── requirements.txt          # Python dependencies
└── README.md
```

Running the main notebook also creates a `figures/` folder with every plot saved as a PNG, which we used for the presentation slides.

## Setup

Requires **Python 3.10 or newer**.

```bash
git clone https://github.com/<owner>/CSC4601-UMAP-nororism-karriv-kogantiy.git
cd CSC4601-UMAP-nororism-karriv-kogantiy
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebook

```bash
jupyter notebook UMAP_Term_Project.ipynb
```

Then select **Kernel > Restart & Run All**.

- The whole notebook takes about **5 to 10 minutes** on a laptop. Most of that is the t-SNE part of the scaling experiment.
- The first UMAP call takes around 20 to 40 seconds, because umap-learn compiles its functions with Numba. The notebook runs a warm-up cell first, so this compile time isn't counted in the timing results.
- Exact timings depend on your computer, but the trends should match. For the cleanest timing results, run it plugged in with other heavy apps closed.

## Reproducibility

- Every random step uses `random_state = 42`, so every result except the timings is the same on every run.
- Setting `random_state` turns off multithreading in UMAP. This is on purpose, so results are reproducible.
- umap-learn 0.6 added a newer optimizer. The notebook sets `compatibility_layout=True` (when available) to use the original algorithm from the 2018 paper, which is what our presentation describes. Older versions only have the original, so the notebook works on them too.
- Different scikit-learn versions can shift some results slightly, because UMAP uses scikit-learn for parts of the pipeline and the t-SNE comparison comes from scikit-learn.

Versions used for the results above:

| Package | Version |
| --- | --- |
| numpy | 2.1.3 |
| scikit-learn | 1.6.1 |
| umap-learn | 0.6.0 |

## Notebook outline

| Part | Topic |
| --- | --- |
| 1 | The data |
| 2 | Linear baseline (PCA) |
| 3 | Fitting UMAP |
| 4 | What UMAP builds internally: the neighbor graph, symmetrizing, the similarity curve, the cross-entropy cost, and gradient descent |
| 5 | Predicting on new data with `transform()` |
| 6 | Comparing PCA, t-SNE and UMAP |
| 7 | Hyperparameters (`n_neighbors` and `min_dist`) |
| 8 | Time and space complexity |

## References

- McInnes, L., Healy, J., and Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426. https://arxiv.org/abs/1802.03426
- McInnes, L. et al. *umap-learn documentation.* https://umap-learn.readthedocs.io
- Alpaydin, E. and Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49
- van der Maaten, L. and Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research*, 9, 2579 to 2605.
- Venna, J. and Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: An experimental study. *ICANN 2001*, 485 to 491.
- Dong, W., Charikar, M., and Li, K. (2011). Efficient k-nearest neighbor graph construction for generic similarity measures. *Proceedings of WWW 2011*, 577 to 586.
