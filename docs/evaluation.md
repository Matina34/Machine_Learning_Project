# Evaluation

## 1. Objective of the evaluation

The model objective is to help a hotel manager to:

1. **find the bookings that are likely to be cancelled**, so the hotel can act on them (reminder email, deposit request, controlled overbooking):
2. **estimate the revenue at risk**, computed as the sum over bookings of *cancellation probability × booking value* (`price_per_night × total_nights`).

The evaluation therefore checks three things: 
1.how well the model **ranks** bookings by risk
2.how **useful** the list of flagged bookings is
3.how **reliable** the predicted probabilities are.

## 2. Evaluation protocol

The data is split **by arrival date**, to reproduce real use: the model is trained on the past and evaluated on the future.

| Set | Rows | Period | Role |
|---|---|---|---|
| Train | 71,632 | 2015-07-01 → 2016-11-07 | fit the models |
| Validation | 23,878 | 2016-11-07 → 2017-04-22 | all decisions: hyperparameters, early stopping, calibration, thresholds, **choice of the final model** |
| Test | 23,878 | 2017-04-22 → 2017-08-31 | used **once**, to report the performance of the chosen model |

The test set was never used to make a decision, so its scores estimate the performance on new bookings.

## 3. Metrics and why we use them
 
Cancellations are 37% of the bookings, so accuracy alone is misleading: a model that never predicts a cancellation already reaches 65% accuracy on the validation set and catches nothing.
 
We therefore use metrics that answer the questions the hotel actually asks.
 
To measure how well the model ranks risky bookings above safe ones, we use the **PR-AUC** as our main metric, together with the **ROC-AUC**. Both are independent of any threshold, and the PR-AUC focuses on the cancelled class, which is the one that matters.
 
To measure how useful the list of flagged bookings is, we use **recall**, **precision** and the **F1-score**. Recall is the share of real cancellations that the model detects. Precision is the share of flagged bookings that really cancel, which reflects the cost of acting on false alarms. The F1-score balances the two and is used to choose the threshold.
 
To measure how reliable the probabilities are, we use the **Brier score** and the **log loss**, where lower is better. This matters because the revenue at risk is computed directly from the probabilities, so they must be honest.
 
Finally, to see what the results mean in euros, we use the **revenue error**: the difference between the predicted revenue at risk and the revenue actually lost, divided by the revenue actually lost.
 
A booking is flagged as "will cancel" when its predicted probability is above a **threshold**. The threshold of each model was chosen on the validation set to maximise the F1-score. The chosen thresholds are lower than 0.5 (between 0.25 and 0.41), because missing a cancellation, which means a lost room, costs the hotel more than a false alarm, which only means an extra reminder email.
 
## 4. Candidate models (validation set)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Log loss |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.41 | 0.790 | 0.678 | 0.764 | 0.718 | 0.871 | 0.809 | 0.138 | 0.421 |
| Random Forest (calibrated) | 0.30 | 0.812 | 0.704 | 0.799 | 0.749 | 0.898 | 0.842 | 0.124 | 0.385 |
| Gradient Boosting (calibrated) | 0.25 | 0.778 | 0.630 | 0.883 | 0.735 | 0.900 | 0.847 | 0.121 | 0.368 |
| XGBoost | 0.30 | 0.821 | 0.737 | 0.758 | 0.748 | 0.906 | 0.852 | 0.122 | 0.366 |
| **CatBoost (tuned)** | **0.30** | **0.824** | **0.736** | **0.774** | **0.755** | **0.907** | **0.853** | **0.121** | **0.364** |
| Soft Voting (0.65 CatBoost + 0.35 XGBoost) | 0.30 | 0.824 | 0.738 | 0.770 | 0.753 | 0.908 | 0.854 | 0.120 | 0.362 |

KNN was discarded earlier: its best validation F1 was 0.660, clearly below the other models, and predicting with it is very slow on 70,000 bookings.

**Overfitting check (ROC-AUC, train → validation):**

| Model | Train | Validation | Gap |
|---|---|---|---|
| Logistic Regression | 0.929 | 0.871 | −0.058 |
| Random Forest | 0.968 | 0.898 | −0.070 |
| Gradient Boosting | 0.969 | 0.900 | −0.069 |
| XGBoost | 0.965 | 0.906 | −0.059 |
| **CatBoost** | **0.962** | **0.907** | **−0.055** |
| Soft Voting | 0.964 | 0.908 | −0.056 |

**What the results show:**

- The boosting models (XGBoost, CatBoost, Soft Voting) are the best group on every metric. Logistic Regression is clearly behind (PR-AUC 0.809 vs 0.853), because it cannot capture interactions between variables (for example, long lead time *and* no deposit).
- Inside the best group, the differences are at most 0.003. This is within random variation: another random seed could change the order.
- Gradient Boosting has the highest recall (0.883) but the lowest precision (0.630): with its threshold, it flags many bookings that do not cancel.
- The models reach a similar level because they all use the same information; the limit comes from the data rather than from the algorithm.

## 5. Choice of the final model: tuned CatBoost (threshold 0.3)

1. **Best or tied for best** on every validation metric (F1 0.755, PR-AUC 0.853, Brier 0.121).
2. **Simpler than Soft Voting**: the ensemble is better by only 0.001, but needs two models to be trained, saved and explained.
3. **Smallest gap between train and validation** (−0.055), so the most stable on new data.
4. **Native handling of categorical variables** (country, agent, market segment…), with no one-hot encoding.

**Confusion matrix of CatBoost on the validation set** (threshold 0.3, 8,360 real cancellations): about 6,470 cancellations detected, 1,890 missed, 2,320 false alarms and 13,200 bookings correctly predicted as not cancelled.

## 6. Final result on the test set

| Metric | CatBoost (tuned), test |
|---|---|
| Accuracy | 0.798 |
| Precision | 0.754 |
| Recall | 0.751 |
| F1-score | 0.753 |
| ROC-AUC | 0.885 |
| PR-AUC | 0.844 |
| Brier | 0.146 |
| Log loss | 0.429 |
| Predicted revenue at risk | €4,248,904 |
| Actual lost revenue | €5,280,541 |
| Revenue error | −19.5% |

The test F1 (0.753) is the same as on validation (0.755): the model choice holds on new data.

## 7. What the results mean in real use

On a period like the test period (about 9,800 cancellations among 23,900 bookings):

- the model **detects about 3 cancellations out of 4** (recall 0.751), about 7,300 bookings;
- **3 flagged bookings out of 4 really cancel** (precision 0.754); the 4th is a false alarm, so actions on flagged bookings should be low-cost (reminder, confirmation request, deposit offer) rather than cancelling the booking;
- about **1 cancellation out of 4 is missed** (≈2,400 bookings), so overbooking decisions should keep a safety margin;
- the **revenue at risk is underestimated by about 20%** (€4.25M predicted vs €5.28M lost).

## 8. Limitations

- **Change over time**: the test period (summer 2017) has more cancellations (41%) than the validation period (35%). The probabilities are therefore too low on the test period, which explains the −19.5% revenue error and the small drop in ROC-AUC (0.907 → 0.885).
- **Optimistic validation scores** for some models: XGBoost and CatBoost used the validation set for early stopping, and the calibrated models were calibrated on it. The test set is not affected.
- **Duplicated bookings**: the dataset has no booking ID, so duplicated rows cannot be identified with certainty.

## 9. Conclusion

The tuned CatBoost model ranks bookings well by cancellation risk (test PR-AUC 0.844) and gives a balanced list of risky bookings (precision and recall ≈ 0.75). It is suitable to **prioritise** actions on bookings. For the **revenue at risk in euros**, its probabilities should be recalibrated on recent data (for example, a calibration on the latest months, as done for Random Forest and Gradient Boosting), and the model should be retrained regularly, because cancellation behaviour changes with the season and over time.