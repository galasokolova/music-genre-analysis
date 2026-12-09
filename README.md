# Music Analysis with Supervised and Unsupervised Learning

**Machine Learning — Academic Project**

**Author:** Galina Sokolova

## 1. Project Overview

This project investigates the relationship between musical audio features and music genres using supervised and unsupervised machine learning techniques.

The main objective is to determine whether measurable musical characteristics can be used to predict existing music genres and discover meaningful groups of tracks without predefined labels.

The project addresses three research questions:

- How accurately can machine learning models classify music genres using audio features?
- Which musical characteristics contribute most to classification and dimensionality reduction?
- Do naturally discovered clusters correspond to existing music genres?

## 2. Dataset

The project uses the Spotify dataset, which contains musical tracks, audio characteristics, and genre labels.

| Dataset characteristic | Value |
|---|---:|
| Original observations | 114,000 |
| Removed duplicate observations | 10,997 |
| Removed invalid observations | 1 |
| Cleaned observations | 103,002 |
| Original music genres | 114 |
| Original input features | 14 |
| Transformed input features | 29 |
| Missing values after cleaning | 0 |

### Input Features

**Numerical features:**

- Duration
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo

**Categorical features:**

- Musical key
- Time signature

**Binary features:**

- Explicit content
- Musical mode

**Target variable:**

- `track_genre`

## 3. Technologies

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Git and GitHub
- Visual Studio Code

## 4. Project Structure

```text
music-genre-analysis/
│
├── data/
│   ├── spotify.csv
│   └── spotify_cleaned.csv
│
├── figures/
│   └── Exported research visualizations
│
├── learning/
│   └── python_practice.ipynb
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_supervised_learning.ipynb
│   └── 04_unsupervised_learning.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

The cleaned dataset is generated locally during data preparation and is not tracked in the Git repository.

The `learning/` directory contains supplementary Python practice exercises and is not required to reproduce the main research.

## 5. Research Workflow

### 5.1. Dataset Exploration

The initial exploratory data analysis includes:

- Dataset structure and descriptive statistics.
- Missing value detection.
- Duplicate detection.
- Genre distribution.
- Audio feature distributions.
- Correlation analysis.
- Identification of invalid observations.

### 5.2. Data Preprocessing

The preprocessing stage includes:

- Removal of duplicate and invalid observations.
- Feature selection.
- One-Hot Encoding of categorical variables.
- Feature standardization.
- Preparation of training and testing datasets.
- Validation of transformed data.

For supervised learning, preprocessing pipelines are fitted on training data to prevent data leakage.

Identical feature vectors are grouped during dataset splitting to prevent the same feature combinations from appearing in both training and testing datasets.

## 6. Supervised Learning

Three classification algorithms were implemented and evaluated:

- Logistic Regression
- Decision Tree
- Linear Support Vector Machine (Linear SVM)

### 6.1. Experimental Setup

| Parameter | Value |
|---|---:|
| Selected genres | 15 |
| Total observations | 12,018 |
| Training observations | 9,615 |
| Testing observations | 2,403 |
| Input features after transformation | 29 |
| Random state | 42 |
| Primary evaluation metric | Macro F1 Score |

The selected genres are acoustic, blues, classical, hard-rock, hip-hop, house, jazz, metal, piano, pop, r-n-b, rock, soul, techno, and trance.

All three models were evaluated using the same testing dataset.

### 6.2. Model Performance

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3820 | 0.3586 | 0.3628 | 0.3586 | **0.3471** | 0.3670 |
| Decision Tree | 0.3021 | 0.2755 | 0.2499 | 0.2755 | 0.2417 | 0.2665 |
| Linear SVM | 0.3637 | 0.3349 | 0.3005 | 0.3349 | 0.2935 | 0.3189 |

Logistic Regression achieved the highest performance across all reported evaluation metrics.

### 6.3. Generalization Performance

| Model | Training Macro F1 | Testing Macro F1 | Difference |
|---|---:|---:|---:|
| Logistic Regression | 0.3640 | 0.3471 | 0.0168 |
| Decision Tree | 0.2678 | 0.2417 | 0.0260 |
| Linear SVM | 0.3144 | 0.2935 | 0.0209 |

The relatively small differences between training and testing performance do not indicate substantial overfitting.

However, the overall classification performance suggests that the selected features and models have limited ability to distinguish between certain music genres.

### 6.4. Classification Findings

Classical, techno, and trance were among the most successfully classified genres.

Rock, jazz, soul, blues, and pop were considerably more difficult to classify.

Frequently observed classification errors included:

| Actual genre | Predicted genre |
|---|---|
| Hard-rock | Metal |
| Techno | Trance |
| Classical | Piano |
| Soul | Acoustic |
| Jazz | Acoustic |

These results suggest that different music genres may share similar measurable audio characteristics.

## 7. Unsupervised Learning

Unlike supervised learning, the unsupervised learning stage uses the complete cleaned dataset containing 103,002 observations and 114 original genres.

Genre labels are excluded from model training and used only for external evaluation and interpretation.

### 7.1. Principal Component Analysis (PCA)

PCA was applied to 29 standardized features to investigate the structure of the dataset and reduce dimensionality for visualization.

| Principal component | Explained variance |
|---|---:|
| PC1 | 11.38% |
| PC2 | 6.11% |
| PC1 + PC2 | 17.48% |

PC1 is strongly associated with loudness, energy, and acousticness.

PC2 is strongly associated with time signature and speechiness.

Since the first two principal components retain only 17.48% of the total variance, they are used for visualization rather than as the input for K-Means clustering.

### 7.2. K-Means Clustering

K-Means clustering was performed in the complete standardized 29-dimensional feature space.

The number of clusters was evaluated using:

- Elbow Method
- Silhouette Score

Candidate models with K values ranging from 2 to 15 were investigated.

A sample of 20,000 observations was used for candidate model training, while 5,000 observations were used for silhouette evaluation.

K = 15 achieved the highest Silhouette Score within the investigated range.

The final model was trained on all 103,002 observations.

| Parameter | Value |
|---|---:|
| Number of clusters | 15 |
| Training observations | 103,002 |
| Input dimensions | 29 |
| Candidate Silhouette Score | 0.287367 |
| Final Silhouette Score | 0.281131 |
| Smallest cluster | 130 tracks |
| Largest cluster | 15,558 tracks |

![K-Means Elbow Method](figures/unsupervised_kmeans_elbow.png)

![K-Means Clusters in PCA Space](figures/unsupervised_clusters_pca.png)

### 7.3. Cluster Profiling

Cluster profiling was performed using:

- Numerical audio feature distributions.
- Musical key distributions.
- Time signature distributions.
- Explicit content percentages.
- Major and minor mode distributions.
- Original genre composition.

The analysis revealed that musical key and time signature strongly influenced the discovered cluster structure.

Ten clusters contained tracks with only one musical key.

Fourteen clusters had a dominant time signature representing at least 99% of their observations.

![Musical Key Distribution](figures/unsupervised_cluster_keys.png)

![Time Signature Distribution](figures/unsupervised_cluster_time_signature.png)

### 7.4. External Evaluation

The discovered clusters were compared with the original genre labels using external evaluation metrics.

| Metric | Result |
|---|---:|
| Silhouette Score | 0.281131 |
| Adjusted Rand Index (ARI) | 0.001879 |
| Normalized Mutual Information (NMI) | 0.022871 |
| Overall weighted genre purity | 2.09% |

The results demonstrate very weak agreement between the discovered clusters and the original music genres.

Most clusters contain a broad mixture of genres.

### 7.5. Cluster 9 — An Interesting Exception

Cluster 9 represents a small but distinctive group of tracks.

| Characteristic | Value |
|---|---:|
| Number of tracks | 130 |
| Dominant genre | Sleep |
| Genre purity | 80.77% |
| Mean tempo | 5.58 BPM |
| Mean danceability | 0.0191 |
| Mean energy | 0.1432 |
| Mean loudness | -21.74 d