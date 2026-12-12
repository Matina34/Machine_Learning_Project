# Evaluation
 
## 1. Objective
 
The model should help a hotel manager to:
 
1. **find the bookings that are likely to be cancelled**, so the hotel can act on them (reminder email, deposit request, controlled overbooking);
2. **estimate the revenue at risk**: the sum over bookings of *cancellation probability × booking value* (`price_per_night × total_nights`).
 
## 2. Protocol
 
The data is split **by arrival date**: the model is trained on the past and evaluated on the future, as in real use.
 
| Set | Rows | Period | Role |
|---|---|---|---|
| Train | 71,632 | 2015-07-01 → 2016-11-07 | fit the models |
| Validation | 23,878 | 2016-11-07 → 2017-04-22 | all decisions: hyperparameters, thresholds, calibration, final model |
| Test | 23,878 | 2017-04-22 → 2017-08-31 | used once, to report the final result |
 
## 3. Metrics
 
Cancellations are 37% of the bookings, so accuracy alone is misleading means a model that never predicts a cancellation already reaches 65% accuracy on the validation set.
 
- **PR-AUC** (main metric) and **ROC-AUC**: how well the model ranks risky bookings, independent of any threshold.
- **Recall**: the rate of real cancellations that the model caught. **Precision**: the rate of flagged bookings that were really cancelled. **F1-score**: the balance of the two, used to choose the threshold.
- **Brier score** and **log loss** (lower is better): how reliable the probabilities are, since the revenue at risk is built from them.
- **Revenue error**: (predicted revenue at risk − revenue actually lost) / revenue actually lost.
 
Each model's threshold was chosen on the validation set to maximise the F1-score. All thresholds are below 0.5 (0.25 to 0.41), because a missed cancellation costs the hotel more than a false alarm.
 
## 4. Candidate models (validation set)
 
| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.41 | 0.678 | 0.764 | 0.718 | 0.871 | 0.809 | 0.138 |
| Random Forest (calibrated) | 0.30 | 0.704 | 0.799 | 0.749 | 0.898 | 0.842 | 0.124 |
| Gradient Boosting (calibrated) | 0.25 | 0.630 | 0.883 | 0.735 | 0.900 | 0.847 | 0.121 |
| XGBoost | 0.30 | 0.737 | 0.758 | 0.748 | 0.906 | 0.852 | 0.122 |
| **CatBoost (tuned)** | **0.30** | **0.736** | **0.774** | **0.755** | **0.907** | **0.853** | **0.121** |
| Soft Voting (0.65 CatBoost + 0.35 XGBoost) | 0.30 | 0.738 | 0.770 | 0.753 | 0.908 | 0.854 | 0.120 |
 
KNN is not in the table: its best validation F1 was 0.660, and predicting on the training set took too long, so we also left it out of the confusion matrices and comparison charts.
 
The boosting models (XGBoost, CatBoost, Soft Voting) are the best group, within 0.003 of each other, which is within random variation. Logistic Regression is clearly behind, because it cannot capture interactions between variables.
 
## 5. Final model: calibrated CatBoost (threshold 0.3)
 
We chose CatBoost because:
1.It is best or tied for best on every validation metrix.
2.It is simpler than Soft Voting (one model instead of two, for a difference of 0.001).
3.It has the smallest gap between training and validation ROC-AUC (−0.055).
4.It handles categorical variables directly.
 
CatBoost underestimated the revenue at risk, so we calibrated its probabilities on the validation set with a sigmoid calibration. The model is not retrained; only its probabilities are adjusted. The threshold of 0.3 stayed the best after calibration.
 
| | Validation, before | Validation, after | Test, before | Test, after |
|---|---|---|---|---|
| F1-score | 0.755 | 0.754 | 0.753 | 0.753 |
| Brier | 0.121 | 0.122 | 0.146 | 0.147 |
| Revenue error | −13.3% | −1.6% | −19.5% | −8.8% |
 
On validation, calibration reduced the revenue error from −13.3% to −1.6% with the same F1-score, so we kept the calibrated model. The test set confirmed it (−19.5% to −8.8%). The ranking (ROC-AUC, PR-AUC) does not change, and the Brier score is slightly worse, so the gain is in the total revenue estimate.
 
## 6. Result on the test set
 
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Revenue error |
|---|---|---|---|---|---|---|---|
| 0.797 | 0.750 | 0.757 | 0.753 | 0.885 | 0.844 | 0.147 | −8.8% (€4.81M predicted, €5.28M lost) |
 
The test F1 is almost the same as on validation (0.754), so the choice holds on new data. In practice, the model catches about 3 cancellations out of 4, and 3 out of 4 flagged bookings really cancel, so actions on flagged bookings should be low-cost (reminder, deposit request).
 
## 7. Limitations
 
- The test period (summer 2017) has more cancellations (41%) than the validation period (35%), which explains the remaining −8.8% revenue error and the drop in ROC-AUC from 0.907 to 0.885.
- Validation scores are slightly optimistic: early stopping and calibration used the validation set. The test set is not affected.
- The dataset has no booking ID, so duplicated bookings cannot be identified.
 
## 8. Conclusion
 
The calibrated CatBoost ranks bookings well (test PR-AUC 0.844) and gives a balanced list of risky bookings (precision and recall ≈ 0.75). It is useful to decide which bookings to act on first. The calibration should be repeated on recent data and the model retrained regularly, because cancellation behaviour changes over time.
 