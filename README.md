# HyperSketch

### High-Dimensional Machine Learning Acceleration via Randomized Linear Algebra

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?logo=numpy) ![SciPy](https://img.shields.io/badge/SciPy-Sparse_Linear_Algebra-8CAAE6?logo=scipy) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine_Learning-F7931E?logo=scikitlearn) ![Jupyter](https://img.shields.io/badge/Jupyter-Reproducible_Experiments-F37626?logo=jupyter) ![Dataset](https://img.shields.io/badge/Dataset-KDD_Cup_1999-555555)

A high-dimensional machine learning acceleration framework leveraging modern randomized numerical linear algebra, Johnson–Lindenstrauss embeddings, Gaussian random projections, and sparse CountSketch to accelerate K-means clustering and least-squares linear regression while preserving essential geometric and statistical properties of large datasets.

HyperSketch benchmarks Gaussian random projections, sparse CountSketch embeddings, original-space centroid reconstruction, and randomized least-squares solvers on nearly half a million network connection records. It evaluates not only computational speed but also approximation quality, numerical stability, and the failure modes of aggressive compression.

[Explore the executed notebook](CSE558_2024514.ipynb) · [Read the technical report](CSE558_2024514.pdf)

## At a glance

| Dataset scale | Projected K-means | CountSketch regression | Sparse vs. dense |
|---|---|---|---|
| **494,021 × 116** | **4.23× faster** at 20 dimensions | **24.93× faster** at 5,000 sketch rows | **87.36× faster** sketch construction/application |
| 57.3 million feature values | 1.60% mean objective increase | 2.63% mean loss increase | Comparable mean approximation ratios |

> Results are from the saved notebook execution in Google Colab. Each headline compares a specific measured configuration against its corresponding baseline; timing excludes the separate original-space evaluation and, for projected clustering, centroid reconstruction. These are experimental observations, not universal speed guarantees.

## Contents

- [Motivation](#motivation)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Mathematical foundations](#mathematical-foundations)
- [Experimental design](#experimental-design)
- [Results and analysis](#results-and-analysis)
- [Implementation details](#implementation-details)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Generated artifacts](#generated-artifacts)
- [Reproducibility and validation](#reproducibility-and-validation)
- [Limitations and roadmap](#limitations-and-roadmap)
- [References and authorship](#references-and-authorship)

## Motivation

Many machine learning workloads operate on matrices that are expensive to process repeatedly. Clustering scales with the number of observations, features, clusters, and optimization iterations; ordinary least squares can become expensive when a tall design matrix must be factorized. Randomized numerical linear algebra (RandNLA) offers a different approach: solve a smaller problem whose geometry approximately represents the original one.

The central research question is whether computational savings can be achieved without sacrificing too much objective quality. HyperSketch investigates two complementary compression strategies:

- **Feature-space compression:** reduce the number of columns through Gaussian random projection before clustering.
- **Observation-space compression:** reduce the number of rows through sparse randomized hashing before solving least squares.

Rather than reporting speed alone, the framework measures original-space objective values, trial-to-trial variability, residual preservation, and the effect of sketch dimension on stability. It also includes a controlled sparse-versus-dense comparison and documents cases where compression performs poorly.

## Capabilities

| Component | Implementation |
|---|---|
| Dataset ingestion | Automatic KDD Cup 1999 retrieval using scikit-learn |
| Feature engineering | One-hot encoding, numeric conversion, constant-column removal, min–max scaling |
| Reference clustering | Full-feature K-means with 15 clusters and five initializations |
| Random projection | Independent Gaussian matrices with variance 1/m |
| Centroid reconstruction | Original-cluster means and Moore–Penrose pseudoinverse lifting |
| Geometry diagnostics | Squared pairwise distance and fixed-partition objective distortion |
| Reference optimization | Full-data ordinary least squares without an intercept |
| Sparse sketching | CSR CountSketch with one signed nonzero per input observation |
| Dense sketching | Blockwise Gaussian matrix multiplication |
| Statistical evaluation | Independent repetitions, means, sample standard deviations, observed ranges |
| Numerical safeguards | Finite-value checks, objective comparisons, nonempty-cluster assertions |
| Research outputs | CSV tables, compressed NPZ distributions, PNG plots, generated PDF report |

## Architecture

```mermaid
flowchart TD
    A[KDD Cup 1999 data] --> B[Encode categorical features]
    B --> C[Remove constants and min-max scale]
    C --> D[Shared feature matrix D]
    D --> E[Full-space K-means]
    D --> F[Gaussian feature projection]
    F --> G[Projected K-means]
    G --> H[Cluster-mean reconstruction]
    G --> I[Pseudoinverse reconstruction]
    E --> J[Original-space objective comparison]
    H --> J
    I --> J
    D --> K[Pairwise and fixed-partition distortion]
    D --> L[Full least squares]
    D --> M[Sparse CountSketch]
    M --> N[Sketched least squares]
    L --> O[Full-data loss comparison]
    N --> O
    L --> P[Residual norm experiments]
    D --> Q[Matched 50000-row subset]
    Q --> R[Sparse vs dense sketch benchmark]
    J --> S[Tables, plots and technical report]
    K --> S
    O --> S
    P --> S
    R --> S
```

The current implementation is notebook-based: the pipeline components are organized as executable cells and helper functions, not as independently deployed services or a packaged Python SDK.

## Dataset and preprocessing

The project uses the default 10% subset of the KDD Cup 1999 network intrusion dataset, retrieved directly through `sklearn.datasets.fetch_kddcup99`. No manually downloaded CSV is required.

```python
from sklearn.datasets import fetch_kddcup99

kdd = fetch_kddcup99(subset=None, as_frame=True)
```

| Property | Observed value |
|---|---:|
| Observations | 494,021 |
| Processed features | 116 |
| Removed constant columns | 2 |
| Numerical matrix storage | float32 |
| Objective accumulation / least-squares arithmetic | float64 |
| Numerical rank of processed matrix | 113 |
| Saved execution preprocessing time | 25.07 s |

Preprocessing consists of the following stages:

1. Separate `protocol_type`, `service`, and `flag` from the numerical attributes.
2. One-hot encode these three categorical variables with unknown-category handling enabled.
3. Convert remaining attributes to floating-point numerical values and concatenate them with the encoded features.
4. Remove columns with zero observed range to avoid division by zero.
5. Apply independent min–max normalization to each remaining column.
6. Store the resulting matrix in contiguous float32 format and verify dimensions, finite values, and the expected [0, 1] range.

For least squares, normal connections are encoded as 0 and attack connections as 1. This binary target is used to investigate optimization fidelity, not to claim a validated intrusion detection classifier.

## Mathematical foundations

### 1. Gaussian random projection

Let `D` be an n × d matrix. A Gaussian projection `A` of shape m × d is sampled with independently distributed entries:

$$A_{ij} \sim \mathcal{N}(0,1/m), \qquad E=DA^\top.$$

The compressed matrix `E` has n rows and m features, where m is smaller than d. For any fixed nonzero vector x, the transformation preserves squared length in expectation:

$$\mathbb{E}[\|Ax\|_2^2]=\|x\|_2^2.$$

For independent Gaussian draws, the ratio follows a scaled chi-square distribution:

$$\frac{\|Ax\|_2^2}{\|x\|_2^2}\sim\frac{\chi_m^2}{m}, \qquad \operatorname{Var}=\frac{2}{m}.$$

This is closely related to the Johnson–Lindenstrauss phenomenon. It motivates using smaller feature spaces while retaining useful geometric information. The tested dimensions are empirical configurations; the project does not claim a uniform distortion guarantee over every pair in the dataset.

### 2. Clustering objective and centroid reconstruction

The reference K-means objective evaluates the squared distance of each observation to its nearest supplied centroid:

$$J(D,B)=\sum_{i=1}^{n}\min_{1\le j\le k}\|D_i-B_j\|_2^2.$$

After fitting K-means in projected space, HyperSketch compares two ways of obtaining original-space centroids.

**Cluster-mean lifting.** For projected cluster assignments C, reconstruct the original-space mean of each assigned group:

$$\widehat b_j=\frac{1}{|C_j|}\sum_{i\in C_j}D_i.$$

This is the minimizer of squared error for that fixed original-space partition. The final objective allows each point to select its nearest reconstructed centroid.

**Pseudoinverse lifting.** For a projected centroid c, compute its minimum-norm preimage:

$$b_j^+=A^+c_j.$$

When m is smaller than d, information in the null space of A is unavailable. Consequently, pseudoinverse lifting does not generally reconstruct the original cluster mean. The benchmark quantifies this distinction instead of assuming that a projected centroid can be inverted accurately.

### 3. Fixed-partition distortion

For fixed cluster labels, the within-cluster sum of squares can be evaluated without explicitly constructing all centered residuals:

$$J_{\mathrm{fixed}}(D,C)=\sum_i\|D_i\|_2^2-\sum_j\frac{\|\sum_{i\in C_j}D_i\|_2^2}{|C_j|}.$$

HyperSketch compares the projected-to-original fixed-partition cost ratio with individual pairwise squared-distance ratios. These two diagnostics answer different questions: aggregate cluster geometry may remain relatively stable even when particular point pairs are distorted.

### 4. Sparse CountSketch

CountSketch compresses the observation dimension using a random hash h and independent random signs s. Each column of the sketch matrix S contains exactly one nonzero value:

$$S_{h(i),i}=s_i, \qquad h(i)\in\{0,\ldots,m-1\}, \qquad s_i\in\{-1,+1\}.$$

Applying S to a matrix sums signed observations into buckets. The implementation uses SciPy CSR storage, avoiding the construction of an m × n dense sketch matrix.

For a fixed vector v, independent uniform buckets and signs imply:

$$\mathbb{E}[\|Sv\|_2^2]=\|v\|_2^2.$$

The variance of the squared-norm ratio is

$$\frac{2}{m}\left(1-\frac{\sum_i v_i^4}{(\sum_i v_i^2)^2}\right).$$

The corresponding standard deviation is bounded above by the square root of 2/m. This explains why increasing the bucket count generally reduces variability.

### 5. Randomized least squares

The reference solution is obtained using NumPy's least-squares solver:

$$b=\arg\min_a\|Da-y\|_2^2.$$

The sketched solution instead minimizes a smaller objective:

$$\widehat a=\arg\min_a\|SDa-Sy\|_2^2.$$

The primary quality metric is the original-data loss ratio:

$$\rho=\frac{\|D\widehat a-y\|_2^2}{\|Db-y\|_2^2}.$$

A ratio near 1 indicates that the sketched solution preserves the original optimization objective. A small residual on the sketched system alone is not evidence of a good original-data fit.

## Experimental design

| Experiment | Configuration | Repetitions / sample size |
|---|---|---|
| Reference K-means | 116 features, k=15, n_init=5 | One fitted reference |
| Projected K-means | m = 5, 10, 15, 20, 25 | 5 independent projections per m |
| Pairwise distortion | Same five feature dimensions | 10,000 nonidentical sampled pairs, one shared projection per m |
| Fixed-partition distortion | Original reference labels held fixed | 20 independent projections per m |
| Reference regression | Full matrix, no intercept | One full least-squares reference |
| CountSketch regression | m = 50, 100, 200, 500, 1000, 2000, 5000 | 5 independent sketches per m |
| Residual norm preservation | m = 50, 500, 5000 | 100 independent sketches per m |
| Sparse vs. dense comparison | Matched 50,000-row subset, m=500 | 5 repetitions per method |

All random generators are derived from the master seed `2024514`. Both competing centroid reconstruction methods use the same projected clustering within each trial. Both row-sketching methods use exactly the same randomly selected subset for their controlled benchmark.

## Results and analysis

### A. Projected K-means: objective quality vs. runtime

Reference clustering cost: **54,031.5244**. Reference fitting time: **33.3078 seconds**.

| Projected dimensions | Mean cluster-mean ratio | Observed range | Mean pseudoinverse ratio | Mean time (s) |
|---:|---:|---:|---:|---:|
| 5 | 1.1640 | 1.0468–1.4358 | 79.2444 | 4.5100 |
| 10 | 1.0761 | 1.0041–1.1415 | 76.2480 | 4.7458 |
| 15 | 1.0780 | 1.0331–1.1287 | 71.6719 | 6.1421 |
| 20 | **1.0160** | 0.9953–1.0440 | 68.8330 | 7.8655 |
| 25 | 1.0279 | 0.9766–1.0712 | 67.3144 | 7.0396 |

![Original-space cluster-mean objective ratios](assets/q1_cluster_mean_detail.png)

![Projected clustering timings](assets/q1_times.png)

The 20-dimensional configuration achieves the lowest observed mean objective ratio: approximately **1.60%** above the full-feature reference, using **82.76% fewer features**. Projection construction plus projected K-means takes approximately 7.87 seconds, a 4.23× improvement over reference fitting time. The 5-dimensional configuration is faster (approximately 7.39×), but has a 16.40% mean objective increase.

Pseudoinverse reconstruction performs substantially worse, yielding objectives roughly 67–79 times the reference. This is an important negative result: preserving projected distances does not ensure that arbitrary projected centroids can be reconstructed faithfully.

The mean objective is not strictly monotonic with dimension. A few individual ratios fall below 1 because the original K-means reference is a local solution, not a certified global minimum.

### B. Geometric distortion

| Dimensions | Pairwise mean | Pairwise SD | Fixed-partition mean | Fixed-partition SD |
|---:|---:|---:|---:|---:|
| 5 | 1.8958 | 0.7443 | 0.9698 | 0.1458 |
| 10 | 1.3765 | 0.4755 | 0.9777 | 0.1208 |
| 15 | 0.9530 | 0.2769 | 0.9960 | 0.1001 |
| 20 | 1.0564 | 0.2392 | 1.0008 | 0.0571 |
| 25 | 0.8806 | 0.1498 | 1.0222 | 0.0542 |

![Pairwise and partition distortion distributions](assets/q1e_boxplots.png)

Aggregate fixed-partition costs display smaller empirical variation at every tested dimension. Increasing the dimension from 5 to 25 reduces pairwise standard deviation from 0.7443 to 0.1498 and fixed-partition standard deviation from 0.1458 to 0.0542.

The pairwise ratios at a given dimension share a projection, whereas the fixed-partition ratios are measured across independent projections. Thus the observed spread comparison describes these specific experimental distributions; it is not an independent-sample statistical test. The pairwise mean at m=5 is notably above 1, which is compatible with a single shared random projection despite the theoretical expectation of 1 for each fixed pair.

### C. CountSketch least squares

Full-data reference residual sum of squares: **2,949.7888**. Reference solve time: **6.9638 seconds**. Numerical matrix rank: **113**.

| Sketch rows | Mean full loss | Mean loss ratio | Observed ratio range | Mean time (s) |
|---:|---:|---:|---:|---:|
| 50 | 11,016.59 | 3.7347 | 2.8229–5.1038 | 0.2307 |
| 100 | 46,977.05 | 15.9256 | 5.9111–31.6745 | 0.2390 |
| 200 | 6,810.85 | 2.3089 | 2.1430–2.4303 | 0.2536 |
| 500 | 3,813.40 | 1.2928 | 1.2477–1.3644 | 0.3322 |
| 1,000 | 3,338.17 | 1.1317 | 1.1235–1.1416 | 0.4723 |
| 2,000 | 3,143.49 | 1.0657 | 1.0559–1.0798 | 0.2648 |
| 5,000 | 3,027.35 | **1.0263** | 1.0211–1.0340 | 0.2793 |

![CountSketch loss ratios on logarithmic axes](assets/q2_ratio_loglog.png)

![CountSketch solve time versus baseline](assets/q2_times.png)

At 5,000 sketch rows, the solver operates on approximately **1.01% of the original observation count**, achieving a mean full-data loss only 2.63% above the optimum. Sketch construction and solving take approximately 0.279 seconds, compared with 6.964 seconds for the full solve.

**Failure mode near the rank threshold.** At m=100, the effective sketched problem is underdetermined because the original feature matrix has numerical rank 113. The sketched residual is nearly zero, yet the mean original-data loss is almost 16 times the optimal reference loss. This demonstrates why optimization quality must be evaluated in the original problem space. The rank threshold helps explain instability but does not by itself predict the precise error peak.

### D. Residual norm preservation

The full least-squares residual is held fixed, then independently sketched 100 times at each target dimension.

| Sketch rows | Mean squared-norm ratio | Sample standard deviation |
|---:|---:|---:|
| 50 | 0.985794 | 0.198104 |
| 500 | 1.005637 | 0.064651 |
| 5,000 | 0.999890 | 0.018767 |

![Residual norm distribution at m=50](assets/q2d_hist_50.png)
![Residual norm distribution at m=500](assets/q2d_hist_500.png)
![Residual norm distribution at m=5000](assets/q2d_hist_5000.png)

The means remain close to one, while variability decreases substantially with the sketch size. The 100-fold increase in m from 50 to 5,000 reduces empirical standard deviation by approximately 10.56×, consistent with the predicted inverse-square-root scaling.

### E. Sparse versus dense sketching

Both methods use a single matched 50,000-row subset, 500 sketch rows, and five independent repetitions. The timing boundary includes sketch generation and application but excludes solving the resulting least-squares system.

| Method | Mean sketch time | Mean original-subset loss ratio | Observed ratio range |
|---|---:|---:|---:|
| Sparse CountSketch | **0.015543 s** | 1.285848 | 1.2396–1.3498 |
| Dense Gaussian | 1.357778 s | 1.283452 | 1.2392–1.3120 |

CountSketch is approximately **87.36× faster** in this measured sketch-only comparison, while the two mean loss ratios are close. This result supports sparse sketching when application cost is the primary constraint, subject to checking approximation quality for the target problem. It does not establish statistical equivalence or an end-to-end speedup of 87×.

## Implementation details

### Sparse accumulation

The sparse sketch is represented by one signed entry per input row, and the same mapping is applied to the design matrix and target vector.

```python
h = rng.integers(0, m, size=len(X), dtype=np.int32)
sign = rng.choice(np.array([-1., 1.]), size=len(X))
S = sparse.csr_matrix((sign, (h, np.arange(len(X)))),
                      shape=(m, len(X)))
SX = np.asarray(S @ X, dtype=np.float64)
Sy = np.asarray(S @ y, dtype=np.float64)
```

### Memory-aware evaluation

- Original-space nearest-centroid evaluation processes blocks of 32,768 observations.
- Least-squares residual evaluation processes blocks of 50,000 observations.
- Squared-distance and residual computations use float64 accumulation for numerical accuracy.
- Gaussian row sketching uses blocks of 2,000 observations, avoiding allocation of the full dense sketch at once.
- Residual-only CountSketch trials use `numpy.bincount` instead of constructing an explicit sparse matrix.

### Computational complexity

Let n denote the number of rows, d the feature dimension, m the compressed dimension, k the cluster count and T the total number of Lloyd iterations across initializations. The following are leading-order dense arithmetic estimates; actual implementations, memory traffic, and numerical solver choices affect observed runtimes.

| Operation | Approximate arithmetic cost | Key storage |
|---|---|---|
| Full K-means | O(T n k d) | Original matrix and centroids |
| Gaussian feature projection | O(n d m) | Projection and n × m output |
| Projected K-means | O(T n k m) | Projected data and centroids |
| Cluster-mean reconstruction | O(n d) | k × d sums and counts |
| Full least squares (n ≥ d) | O(n d²) | Full design matrix |
| Sparse CountSketch application | O(n d) | O(n + m) sketch storage and m × d output |
| Dense Gaussian row sketch application | O(m n d) | Blockwise sketch and m × d output |
| Sketched least squares (m ≥ d) | O(m d²) | Sketched design matrix |

The complexity table is analytical context, not a measured scaling experiment. The notebook uses full-data evaluations after sketching; their costs are excluded from the headline benchmark timing windows.

### Core helper functions

| Function | Responsibility |
|---|---|
| `rng_for(*parts)` | Derive deterministic child random generators |
| `gaussian_projection(m, d, rng)` | Construct a normalized Gaussian projection |
| `cost_nearest(X, centres, block=32768)` | Evaluate nearest-centroid squared error |
| `partition_cost(X, labels, k=15)` | Evaluate a fixed partition using sufficient statistics |
| `lift_centres(X, labels, k=15)` | Reconstruct original-space cluster means |
| `countsketch(X, y, m, rng)` | Generate and apply a CSR CountSketch |
| `loss(X, y, a, block=50000)` | Compute the original-data regression residual sum of squares |
| `savefig(name)` | Save and display experiment visualizations |

## Getting started

### Option 1: Google Colab

1. Open [`CSE558_2024514.ipynb`](CSE558_2024514.ipynb) in Google Colab.
2. Select **Runtime → Run all**.
3. Allow scikit-learn to retrieve the dataset on the first execution.
4. Inspect the inline tables, diagnostic plots, and printed numerical checks.
5. Download generated artifacts from `results/` if needed.

### Option 2: Local environment

Use a Python 3 environment with sufficient RAM for the full feature matrix and temporary float64 arrays. Exact package versions were not recorded in the supplied experiment, so the following installs compatible package families rather than a locked reproduction environment.

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and start Jupyter:

```bash
python -m pip install numpy scipy pandas scikit-learn matplotlib reportlab jupyter
jupyter notebook CSE558_2024514.ipynb
```

Run all cells in order. The notebook also installs ReportLab automatically if missing. Network access is required for the initial dataset fetch and any missing dependency installation. The implementation is CPU-oriented and does not require a GPU.

## Repository structure

```text
HyperSketch/
├── README.md
├── CSE558_2024514.ipynb     # Executed experiment notebook
├── CSE558_2024514.pdf       # Existing technical report
└── assets/                 # Selected figures extracted from notebook outputs
```

The historical notebook and report filenames are retained so that existing links and execution behavior remain valid. The project originated in academic experimentation; this repository documents it as a reusable research benchmark rather than claiming it is a production system.

## Generated artifacts

The notebook creates the following files on execution. The `results/` directory is not included in the original archive; these files are regenerated by running the notebook.

| Artifact | Description |
|---|---|
| `results/dataset_summary.csv` | Dataset dimensions, removed columns, seed |
| `results/q1_all_runs.csv` | 25 projected clustering trials |
| `results/q1_summary.csv` | Aggregated clustering objectives and timings |
| `results/q1e_summary.csv` | Pairwise and partition distortion statistics |
| `results/q1e_distortions.npz` | Raw pairwise and partition distortion distributions |
| `results/q2_all_runs.csv` | 35 CountSketch regression trials |
| `results/q2_summary.csv` | Regression objective and runtime summaries |
| `results/q2d_summary.csv` | Residual preservation statistics |
| `results/q2d_all_trials.npz` | All 300 residual norm ratios |
| `results/q2e_all_runs.csv` | 10 sparse/dense comparison trials |
| `results/q2e_summary.csv` | Aggregate sparse/dense benchmark |
| `results/figures/` | Ten generated PNG visualizations |
| `results/CSE558_2024514_Report.pdf` | Automatically assembled experiment report |

CSV files retain trial identifiers and measured values. NPZ files preserve individual ratios, allowing further analysis without repeating the entire randomized experiment. ReportLab assembles the numerical tables, figures, interpretations, and trial-level appendices into a PDF.

## Reproducibility and validation

The experiment uses deterministic child generators based on `numpy.random.SeedSequence` and a shared master seed. K-means also receives explicit random states. This supports repeatable randomized transformations without relying on a single mutable generator shared across all experiments.

Implemented numerical checks include:

- Feature and target row counts agree; normalized features are finite and lie within [0, 1].
- Cluster reconstruction rejects unexpected empty clusters.
- Reference clustering cost is positive; nearest-centroid and fixed-partition costs are compared with a numerical tolerance.
- Pairwise and fixed-partition distortion ratios are finite and nonnegative (strictly positive for partition ratios).
- Reference regression loss is positive.
- No sketched original-data regression loss improves upon the full least-squares optimum beyond a tolerance of 1e-5 in the ratio.

The saved execution passed the included assertions. These are notebook-level numerical sanity checks, not a standalone unit-test suite or continuous integration pipeline. Runtime and some numerical details can vary with package versions, hardware, BLAS implementation, and thread configuration.

### Interpreting benchmark timings

| Benchmark | Included | Excluded |
|---|---|---|
| Reference K-means | Full-feature fit | Separate objective evaluation |
| Projected K-means | Projection generation, projection application, fit | Centroid lifting, original-space objective evaluation |
| Reference least squares | float64 conversion and least-squares solve | Separate loss and rank calculation |
| CountSketch regression | Sketch generation/application and solve | Original-data loss evaluation |
| Sparse vs. dense | Sketch generation and application | Solve and original-subset loss evaluation |

Reported ranges are observed minima and maxima, not confidence intervals. The full baseline times are single measurements; the randomized timing summaries average five trials.

## Limitations and roadmap

### Current limitations

- Evaluation is based on one historical dataset; generalization to modern network traffic or other workloads has not been established.
- Regression is evaluated on the fitting data using squared error, not held-out classification metrics such as F1, AUROC, or precision and recall.
- K-means is sensitive to initialization and provides a local optimum rather than a globally optimal baseline.
- The experiments use a fixed set of dimensions and a limited number of repetitions for runtime comparisons.
- The implementation loads the full data matrix into memory; sparse sketching is not equivalent to an end-to-end out-of-core pipeline.
- No measured peak memory, cross-hardware benchmark, dependency lockfile, or external test suite is supplied.

### Potential extensions

- Add sparse Johnson–Lindenstrauss transforms, subsampled randomized Hadamard transforms, and leverage-score sampling.
- Explore adaptive sketch sizing based on target distortion and estimated numerical rank.
- Compare sketch-and-solve with sketch-based preconditioning for iterative least-squares solvers.
- Add ridge regression to investigate stability near rank-deficient regimes.
- Evaluate runtime and peak memory across dataset scales, hardware configurations, and controlled thread counts.
- Extract reusable algorithms into Python modules with unit tests, command-line configuration, and CI.
- Validate results on additional datasets and use repeated baseline timing measurements with uncertainty estimates.

These are proposed research directions, not features already implemented.

## References and authorship

**Dataset and implementation resources**

- [KDD Cup 1999 dataset](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html)
- [scikit-learn dataset API](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_kddcup99.html)
- [scikit-learn K-means documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
- [SciPy CSR sparse matrices](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html)

**Further reading** (background resources for the methods, not a claim that they were consulted during the original implementation):

- Johnson and Lindenstrauss, *Extensions of Lipschitz mappings into a Hilbert space* (1984).
- Clarkson and Woodruff, *Low Rank Approximation and Regression in Input Sparsity Time* (2013).
- Woodruff, *Sketching as a Tool for Numerical Linear Algebra* (2014).

**Author:** [Satyam Singh](https://github.com/cavemansatyn-design) — experimental implementation and analysis.

The supplied repository contains no explicit software license. No license or redistribution rights are assumed by this README; consult the author and applicable dataset terms before redistribution.
