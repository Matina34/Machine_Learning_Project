# Models

This document describes the six models and soft voting which are trained to predict hotel booking cancellations (`is_canceled`). All the models use the same preprocessed data (see `Data Preprocessing.md`) and the same train/validation/test split.

---

## Model 1: Logistic Regression

It is a supervised machine learning classification algorithm used to predict the probability of a binary outcome.

Here, it estimates the probability of the hotel booking being cancelled (is_canceled = 1) or not cancelled (is_canceled = 0). 

### How the Model Works

The model calculates a weighted sum of the input features and applies the **sigmoid function** to convert the result into a probability between 0 and 1.

**Sigmoid Function:**

$$
P(y=1 \mid X) = \frac{1}{1 + e^{-z}}
$$

**Where:**

- $X$ represents the input features.
- $z$ represents the weighted sum of the features.
- The output represents the probability of cancellation.

Each feature receives a **coefficient** that determines its influence on the predicted probability.


### Why this model
Logistic regression is an extremely interpretable model. It is very easy to understand. It outputs probabilities directly and gives a reference point for judging whether a more complex model is worth it.


### Architecture
A scikit-learn `Pipeline`:
1. `StandardScaler`: standardizes all features (important for regularized linear models)
2. `LogisticRegression`

### Hyperparameters
| Parameter | Value |
|---|---|
| `C` | 0.1 (fairly strong L2 regularization) |
| `penalty` | `l2` |
| `solver` | `lbfgs` |
| `max_iter` | 2000 (1000 in the first base version) |
| `class_weight` | `None` |
| `random_state` | 42 |

- The strong regularization (`C=0.1`) helps control overfitting. The "tuned" version sort of gave the same results as the base model, which shows the baseline was already well configured.

- The Ridge penalty penalized the large coefficients. 

- lbfgs stands for Limited-memory Broyden–Fletcher–Goldfarb–Shanno. It is an optimization algorithm to find the coefficient for the features. It supports L2 regularization. 

- 2000 limit for iterations gives the optimizer more number of iterations to converge. 

- Class weight set to `None` keeps the actual class weighting (0.37 for cancelled). 

### Decision threshold
The default 0.5 threshold was replaced by the one that **maximizes F1 on the validation set** using the precision–recall curve, giving a threshold of **0.43**. On validation set, this trades a little bit of precision (0.689) for noticeably higher recall(0.752) which means more cancellations were caught. 


### Results

**Probability metrics**

| Set | ROC-AUC | PR-AUC | Brier | Log loss | Revenue at risk error |
|---|---|---|---|---|---|
| Train | 0.929 | 0.900 | 0.101 | 0.313 | +0.0% |
| Validation | 0.872 | 0.810 | 0.137 | 0.419 | +6.6% |
| Test | 0.867 | 0.829 | 0.154 | 0.461 | +16.4% |

**Classification metrics (threshold = 0.43)**

| Set | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Train | 0.855 | 0.784 | 0.811 | 0.797 |
| Validation | 0.794 | 0.752 | 0.689 | 0.719 |

At the default **0.5 threshold**, the validation recall was **0.694** and F1 **0.71**, so the tuned threshold improved recall and F1.

### Observations
- The performance drops from train to validation to test, which means there was mild overfitting. 
- The model **overestimates** revenue at risk on the test set (+16.4%), meaning its probabilities are somewhat too high on newer data.


### Limitations 
- We assume that the features are linear (which might not be true).

---

## Model 2: Gradient Boosting

Gradient Boosting is an ensemble machine learning algorithm that combines multiple decision trees to produce a classification prediction.

Instead of relying on a single decision tree, it builds many shallow trees sequentially, with each subsequent tree attempting to correct the errors(residuals) made by the previous trees. 

The final prediction is calculated as:

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x)
$$

Where:
- $F_m(x)$ = Updated model prediction.
- $F_{m-1}(x)$ = Previous model prediction.
- $h_m(x)$ = New decision tree correcting previous errors.
- $\eta$ = Learning rate (controls the contribution of each tree).

**For classification:** The final output is passed through a sigmoid function to obtain a probability between 0 and 1.

### Why this model
It can capture non-linear effects and feature interactions (e.g. lead time combined with deposit type or market segment). 

### Architecture
A scikit-learn `Pipeline` with `StandardScaler` followed by `HistGradientBoostingClassifier`(fast on large datasets).

### Base Gradient Boosting Model 
Trained with default parameters. It fits the training data very well (ROC-AUC 0.969) but the gap to validation (0.900) shows **overfitting**.

### Hyperparameter tuning (regularization)
To reduce overfitting, the trees were made simpler and regularized:

| Parameter | Default | Tuned |
|---|---|---|
| `max_iter` | 100 | 150 |
| `learning_rate` | 0.1 | 0.1 |
| `max_depth` | None | 4 |
| `max_leaf_nodes` | 31 | 15 |
| `min_samples_leaf` | 20 | 50 |
| `l2_regularization` | 0.0 | 10.0 |
| `random_state` | 1 | 42 |

- increasing the iterations allows the model to build more trees and it learns better 
- a small depth and maximum leaf nodes prevents the trees becoming too complex and overfitting on the training data 
- increasing the minimum samples leaf promotes less complex trees. 
- Increases in the L2 Regularizationn gives a stronger regularization and can reduce overfitting. 

The tuned model reduces the train–validation gap (ROC-AUC 0.954 train vs 0.901 validation) while keeping validation performance equal or slightly better (Brier 0.123 vs 0.125, log loss 0.373 vs 0.379).

### Decision threshold
With the default 0.5 threshold, the tuned model has high precision (0.816) but low recall (0.617): it misses many cancellations. Thresholds of 0.20, 0.25 and 0.30 were tested on the validation set:

| Threshold | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.20 | 0.778 | 0.870 | 0.633 | 0.733 |
| **0.25** | 0.804 | 0.815 | 0.685 | **0.744** |
| 0.30 | 0.813 | 0.757 | 0.722 | 0.739 |

A threshold of **0.25** gives the best F1 and a good balance between recall and precision.

### Results (tuned model)

**Probability metrics**

| Set | ROC-AUC | PR-AUC | Brier | Log loss | Revenue at risk error |
|---|---|---|---|---|---|
| Train | 0.954 | 0.934 | 0.082 | 0.262 | -0.8% |
| Validation | 0.901 | 0.845 | 0.123 | 0.373 | -14.3% |

**Classification metrics (threshold = 0.25)**

| Set | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Train | 0.841 | 0.929 | 0.718 | 0.810 |
| Validation | 0.804 | 0.815 | 0.685 | 0.744 |

### Probability calibration
Gradient boosting is more accurate than logistic regression at ranking bookings, but its raw probabilities **underestimate** cancellations (it predicted ~8,147 cancellations on the test set vs. 9,771 actual). Since probabilities are used to estimate revenue at risk, they need to be reliable.

We therefore calibrated the model with `CalibratedClassifierCV` using **sigmoid (Platt) scaling**. The underlying model is wrapped in `FrozenEstimator` and the calibrator is fitted on the **validation set**. Calibration quality is checked with calibration curves and the Brier score on the test set.

### Test results (calibrated Gradient Boosting)

| Metric | Raw GB | Calibrated GB |
|---|---|---|
| Brier score | 0.152 | 0.144 |
| Predicted cancellations (actual = 9,771) | 8,147 | 9,069 |

| ROC-AUC | PR-AUC | Brier | Log loss | Revenue at risk error |
|---|---|---|---|---|
| 0.875 | 0.838 | 0.144 | 0.426 | -12.0% |

Classification metrics on test at threshold 0.25: accuracy 0.758, recall 0.864, precision 0.655, F1 0.745.

### Observations
- Calibration improves the Brier score and brings the predicted number of cancellations much closer to the actual number.
- The revenue-at-risk estimate is slightly **under**estimated (-12.0%).

---
