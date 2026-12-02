
# Interpretable Machine Learning for Cancer Mutation Prediction

**Master's Thesis | KTH Royal Institute of Technology & Karolinska Institutet**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

## Overview

This repository contains the computational methods, machine learning
models and experimental notebooks developed for my Master's thesis
in Applied Mathematics at KTH Royal Institute of Technology,
conducted at Karolinska Institutet.

The research investigates the integration of statistical learning
and structural biology for interpretable prediction of pathogenic
genetic mutations.

The project combines:

- Large-scale data processing and feature engineering
- Statistical learning and dimensionality reduction
- Bootstrap-based feature stability analysis
- Bayesian deep learning and variational inference
- Gradient-boosted decision trees
- Explainable AI and model interpretability
- High-performance computing (HPC)

## 1. Mathematical Problem Formulation

Given a labelled dataset

$$
\mathcal{D}=\{(\mathbf{x}_i,y_i)\}_{i=1}^{n},
\qquad
\mathbf{x}_i\in\mathbb{R}^{p},
\qquad
y_i\in\{0,1\},
$$

the objective is to estimate the conditional probability

$$
f_{\boldsymbol{\theta}}(\mathbf{x})
\approx
P(Y=1\mid\mathbf{X}=\mathbf{x}),
$$

where each feature vector represents biological and
physicochemical properties of a genetic mutation.

The primary challenge is to construct predictive models
while maintaining statistical robustness and interpretability
in the presence of correlated and heterogeneous features.

## 2. Data Processing and Feature Engineering

The preprocessing pipeline integrates features derived from
multiple biological data sources, including:

| Feature family | Description |
|---|---|
| Evolutionary conservation | phyloP, phastCons and GERP |
| Amino acid substitution | BLOSUM, Grantham, SIFT and PolyPhen |
| Protein structure | Solvent accessibility, secondary structure and pLDDT |
| Molecular dynamics | Normal mode analysis and RMSF |
| Sequence context | Local sequence windows and CpG indicators |
| Protein embeddings | ESM-2 embedding differences |

The pipeline incorporates data harmonisation, missing-value
imputation, feature scaling and correlation-based pruning.

Large-scale preprocessing was performed using high-performance
computing resources.

## 3. Statistical Feature Selection

### Partial Least Squares

Partial Least Squares (PLS) is used to identify representative
directions in correlated feature spaces by maximising covariance
between projected predictors and the response.

For centred predictor matrix $X$ and response vector $y$,
a first-component formulation is

$$
\mathbf{w}^{*}
=
\arg\max_{\|\mathbf{w}\|_2=1}
\operatorname{Cov}^{2}(X\mathbf{w},y).
$$

### Bootstrap Stability Selection

For each bootstrap replicate $b$, a feature selection
procedure produces a subset $S^{(b)}$.

The empirical selection probability of feature $j$ is

$$
\hat{\pi}_j
=
\frac{1}{B}
\sum_{b=1}^{B}
\mathbb{1}\{j\in S^{(b)}\}.
$$

A basic stability-based selection rule is

$$
S_{\mathrm{stable}}
=
\{j:\hat{\pi}_j\geq\tau\}.
$$

The implemented pipeline additionally incorporates confidence
bounds, multiple feature selection methods, consensus selection
and correlation pruning.

## 4. Machine Learning Models

The following model families are investigated:

| Model | Learning framework |
|---|---|
| Logistic Regression | Generalised linear models |
| Naive Bayes | Probabilistic classification |
| Bayesian Neural Network | Variational Bayesian inference |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |

### Bayesian Neural Network

The Bayesian neural network implements Bayes by Backprop
(Blundell et al., 2015).

The intractable posterior distribution

$$
p(\mathbf{w}\mid\mathcal{D})
=
\frac{
p(\mathcal{D}\mid\mathbf{w})p(\mathbf{w})
}{
p(\mathcal{D})
}
$$

is approximated using a diagonal Gaussian variational
distribution

$$
q_{\boldsymbol{\phi}}(\mathbf{w})
=
\prod_{j=1}^{d}
\mathcal{N}(w_j\mid\mu_j,\sigma_j^2).
$$

A scale-mixture Gaussian prior is placed independently
over network parameters:

$$
p(w_j)
=
\pi\mathcal{N}(w_j\mid0,\sigma_1^2)
+
(1-\pi)\mathcal{N}(w_j\mid0,\sigma_2^2).
$$

### Variational Objective

The network is trained by minimising a minibatch
approximation to the negative ELBO:

$$
\mathcal{L}(\boldsymbol{\phi})
=
D_{\mathrm{KL}}
\left(
q_{\boldsymbol{\phi}}(\mathbf{w})
\parallel
p(\mathbf{w})
\right)
-
\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{w})}
\left[
\log p(\mathcal{D}\mid\mathbf{w})
\right].
$$

Differentiable weight sampling is performed using
the reparameterisation trick:

$$
w_j
=
\mu_j+
\operatorname{softplus}(\rho_j)\epsilon_j,
\qquad
\epsilon_j\sim\mathcal{N}(0,1).
$$

### Posterior Predictive Distribution

Predictions are obtained by Monte Carlo integration
over sampled network parameters:

$$
p(y=1\mid\mathbf{x},\mathcal{D})
\approx
\frac{1}{T}
\sum_{t=1}^{T}
\sigma\left(f_{\mathbf{w}^{(t)}}(\mathbf{x})\right),
$$

where

$$
\mathbf{w}^{(t)}
\sim q_{\boldsymbol{\phi}}(\mathbf{w}).
$$

## 5. Hyperparameter Optimisation

Hyperparameter optimisation is performed using Optuna,
with validation ROC AUC as the optimisation objective.

$$
\boldsymbol{\lambda}^{*}
=
\arg\max_{\boldsymbol{\lambda}\in\Lambda}
\operatorname{AUC}
\left(
\mathbf{y}_{\mathrm{val}},
f_{\boldsymbol{\lambda}}(X_{\mathrm{val}})
\right).
$$

## 6. Explainability and Model Evaluation

SHAP is used to investigate feature contributions
to model predictions.

An additive attribution decomposition is given by

$$
f(\mathbf{x})
=
\phi_0+\sum_{j=1}^{p}\phi_j(\mathbf{x}),
$$

on the corresponding model output scale, where
$\phi_j$ represents the attribution of feature $j$.

Model performance is evaluated using:

- ROC AUC
- Matthews Correlation Coefficient (MCC)
- Balanced Accuracy
- F1 Score
- Precision and Recall

Particular emphasis is placed on feature stability,
interpretability and generalisation.

## 7. Repository Structure

    MSc-Thesis-Code/
    |
    |-- EGFR_study/
    |   |-- EGFR_EDA_and_feature_selection.ipynb
    |   |-- EGFR_model_development.ipynb
    |
    |-- large_data_study/
    |   |-- ml_large_data/
    |   |   |-- baselines.py
    |   |   |-- bnn.py
    |   |   |-- tuning.py
    |   |   |-- metrics.py
    |   |
    |   |-- training_notebooks/
    |
    |-- LICENSE
    |-- README.md

### EGFR Study

Protein-specific exploratory data analysis, feature selection
and predictive modelling using mutations in the EGFR protein.

### Large-Scale Study

Multi-protein feature selection, model development,
hyperparameter optimisation and out-of-bag evaluation.

## Technologies

Python · PyTorch · Scikit-learn · NumPy · Pandas · SciPy
· XGBoost · LightGBM · CatBoost · Optuna · SHAP
· Jupyter · Linux · HPC

## References

Blundell, C., Cornebise, J., Kavukcuoglu, K.,
& Wierstra, D. (2015).
[Weight Uncertainty in Neural Networks](https://arxiv.org/abs/1505.05424).

## License

This repository is distributed under the Apache 2.0 License.
