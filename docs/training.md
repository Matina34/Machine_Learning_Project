# Model analysis

## Random Forest

A random forest is a group of decision trees. Each tree is trained on a random sample of the bookings, and at every split it can only look at a random subset of the variables. Each tree gives its own probability of cancellation and the forest takes the average. Since the trees see different data, their mistakes partly cancel out, so the forest is more stable than a single tree.

We first trained a default forest. It fitted the training data almost perfectly (ROC-AUC of 1.00) but only reached about 0.89 on validation. Without a depth limit, the trees simply memorise the training bookings.

To reduce this, we trained a forest with 300 trees and at least 10 bookings per leaf, and then calibrated its probabilities on the validation set. This was our best random forest. At a threshold of 0.3 it reached an F1-score of 0.749 on validation, and on the test set its predicted revenue at risk was 5.0% below the revenue actually lost. We also tried choosing the depth with a validation curve (best value: 20) and limiting each tree to 40,000 bookings, but both did worse than the calibrated forest, so we dropped them.

The forest still overfits, and it ranks the bookings less well than the boosting models (validation ROC-AUC of about 0.89 against 0.91). Since the calibration was fitted on the validation set, the validation scores of this model are slightly optimistic.

## Logistic Regression

Logistic regression predicts the probability of a cancellation as a weighted sum of the features passed through an S-shaped curve. It learns one coefficient per feature, so it is fast and easy to read. We used it as our baseline: if a simple linear model already does well, the more complex models have to beat it by a clear margin to be worth using.

The first problem was the categorical columns (hotel, country, market segment, agent, room type and so on), which the model cannot use as text. We turned them into dummy columns, which gave 356 features, and standardized everything inside a pipeline. Standardizing matters here because the penalty on the coefficients treats all features the same, and a column like lead time would otherwise be penalized very differently from a 0/1 flag.

The second problem was that not every feature acts in a straight line. Some would need a spline, some a log transform, and some work better as a simple flag. We tried giving each group of features its own preprocessing inside the pipeline, but it quickly became complicated, with many manual choices that were hard to check. It made more sense to move to a model that handles these effects on its own, so we kept logistic regression simple and used it as a reference point.

For tuning we tried C values of 0.001, 0.01, 0.1, 1, 10 and 100. The three smallest were almost identical (validation ROC-AUC went from about 0.874 to 0.873 to 0.872) and larger values gave nothing better. This tells us that regularization is not what limits the model, the linear form is. We kept C at 0.1, in the middle of the flat region, and the tuned version gave the same results as the first one.

With C at 0.1, the model reached a ROC-AUC of 0.929 on training and 0.871 on validation, and a PR-AUC of 0.899 and 0.809. The Brier score went from 0.101 to 0.138. On revenue, it was within 0.3% on training. On validation it predicted 2.86 million at risk against 2.68 million actually lost, so it overestimated by 6.6%. At the default threshold of 0.5, validation accuracy was 0.801, recall 0.691, precision 0.726 and F1 0.708.

The best threshold on validation was 0.43 with an earlier version of our preprocessing and became 0.41 after we changed it. This is normal, because the threshold depends on the probabilities the model produces, and those change whenever the features change. At 0.41, validation recall rose from 0.691 to 0.764 while precision fell from 0.726 to 0.678, and accuracy dropped slightly from 0.801 to 0.790. F1 improved a little, from 0.708 to 0.718. In practice, the model flags more bookings and catches about three in four real cancellations, at the cost of more false alarms.

Logistic regression is not our final choice. Its ranking quality was clearly below gradient boosting, and closing that gap would have meant a lot of hand-built features. Its one real strength is that its total revenue estimate was closer than the boosted model's before calibration.

## KNN

KNN predicts whether a booking will be cancelled by looking at the most similar bookings in the training set. For a new booking, it measures the distance across all features to find the closest training bookings, and the share of those neighbours that cancelled becomes the predicted probability. Unlike the other algorithms, KNN does not learn a formula: it memorises the training data and compares new cases directly against it. We chose it as a simple baseline. If comparing similar bookings works well, the data has a clear signal that our more complex models should be able to beat.

Because KNN relies on distances, all features need to be on comparable scales. Without scaling, a column like lead time would overpower binary columns like "has a company". To fix this, we standardized the numeric columns using only the mean and standard deviation of the training set, and applied the same values to validation and test. We turned the text columns into 0/1 columns and left them unscaled. We also grouped the rare agents (under 1% of the training bookings) into an "Other" category so the number of columns stayed manageable. We did all of this on copies of the data, so the group's preprocessing stayed untouched for the other models.

With the default 5 neighbours, our first model reached an F1-score of 0.599 on validation (accuracy 0.750). This beats a dummy baseline that never predicts a cancellation (accuracy 0.650, recall 0), but it still misses too many cancellations.

We then ran a grid search with TimeSeriesSplit, so that every fold is trained on older bookings and tested on newer ones. We tried different numbers of neighbours and two weightings (uniform and by distance). The best setup was 15 neighbours with distance weighting (cross-validated F1 of 0.684). With very few neighbours the model reacts too much to individual noisy bookings, and with too many it smooths away real differences. On validation, lowering the threshold from 0.5 to 0.3 improved F1 from 0.623 to 0.660, because it caught many more cancellations.

On the test set at a threshold of 0.3, KNN reached an F1-score of 0.697 (accuracy 0.727, recall 0.766, precision 0.639). In practice it catches about three out of four real cancellations, but about 36% of the bookings it warns about do not actually cancel.

The training scores of KNN are misleading. With distance weighting, every training booking is its own closest neighbour at a distance of zero, which gives an artificial F1 of 0.983 on training. The real measures are validation and test. KNN is also slow at prediction time, because each new booking is compared to the whole training set, and it gives no feature importance and no well-calibrated probabilities for estimating the revenue at risk. It works fine as a baseline, but we discarded it in favour of the boosted trees.

## Gradient Boosting

Gradient boosting builds many small decision trees one after the other. Each new tree focuses on the mistakes of the previous ones, and its contribution is scaled down by the learning rate. We used scikit-learn's HistGradientBoostingClassifier, which groups the feature values into bins first and trains quickly on our 71,632 training rows and 356 columns. We chose it because trees pick up non-linear effects and interactions by themselves, for example a long lead time combined with a non-refundable deposit and a certain market segment, which is exactly what made the logistic pipeline so awkward. We kept a scaler in the pipeline for consistency with the logistic model, even though trees do not need it.

With the default settings (learning rate 0.1, 100 trees, up to 31 leaves per tree, no depth limit, at least 20 bookings per leaf and no L2 penalty), the model reached a validation ROC-AUC of 0.900 and a PR-AUC of 0.847, well ahead of logistic regression. The training scores were much higher though (ROC-AUC of 0.969 and a log loss of 0.220, against 0.378 on validation), so the model was memorising part of the training period. On validation, at a threshold of 0.5, its accuracy was 0.818, recall 0.612, precision 0.825 and F1 0.702. It also underestimated the lost revenue by 12.8%.

To reduce the overfitting we made each tree weaker. We lowered the maximum depth from unlimited to 4, which limits how many features can interact in one tree. We cut the leaves per tree from 31 to 15 and raised the minimum number of bookings per leaf from 20 to 50, so that no leaf could be built on a handful of unusual bookings, such as a rare agent and country pair. We added an L2 penalty of 10 to shrink the leaf values that rest on little data. Since the individual trees were now simpler, we raised the number of trees from 100 to 150 and left the learning rate at 0.1.

The change worked, but only a little. Training ROC-AUC fell from 0.969 to 0.954 and training log loss rose from 0.220 to 0.262, while validation improved slightly: ROC-AUC went from 0.900 to 0.901, Brier from 0.125 to 0.123 and log loss from 0.378 to 0.372. The gap between training and validation got smaller, but the ranking quality hardly moved. Most of the available signal was already captured by the default model, and what is left is mostly the difference between the training period and the later periods. This is why we did not push the tuning further. The revenue estimate was still too low, 14.4% under the actual loss.

This under-prediction was the real weakness of the model. It ranks bookings well, but its probabilities are too low on later data, so we added a calibration step. We fitted Platt scaling (a small logistic curve) on the validation set, on top of the default gradient boosting model, leaving the trees untouched. We chose Platt scaling over isotonic regression because it has only two parameters and cannot overfit on a limited amount of data the way isotonic regression can. We kept the default model as the base because the tuning had given almost no benefit on validation, and we compared the calibrated version with this same default model, so the test results show the effect of calibration alone.

For the threshold we tried 0.25, 0.30, 0.35 and 0.40 on validation. Lower values caught more cancellations but flagged many more bookings that did not cancel: at 0.25 recall was 0.883 but precision only 0.630, and at 0.40 precision was 0.746 but recall 0.743. The best F1 was at 0.35 (F1 0.748, accuracy 0.814, recall 0.790, precision 0.710), so we used that.

On the test set, the calibrated model reached a ROC-AUC of 0.876, a PR-AUC of 0.839, a Brier score of 0.143 and a log loss of 0.425. At a threshold of 0.35 it had an accuracy of 0.790, recall 0.742, precision 0.743 and F1 0.743. In practice, it catches about three out of four real cancellations, and about one in four of the bookings it warns about does not cancel.

Calibration helped with the probabilities. The test period contained 9,771 real cancellations. Before calibration, the model expected only 8,229 of them (Brier score 0.151), and after calibration it expected 9,108. The revenue estimate was 4.69 million against 5.28 million actually lost, so it is still 11.1% too low. We would treat it as a lower bound.

The performance is lower on the test set than on validation (ROC-AUC of 0.876 against 0.900). The test period is the furthest from the training data, so this is the drift we expect from a split by date, and the test number is the one to quote. The calibration and the threshold were both chosen on the validation set, so the validation scores of the calibrated model are optimistic and only the test set is a fair estimate.

## XGBoost

XGBoost also uses decision trees, and it also builds them one after the other. Each new tree is trained to correct the errors left by the previous trees, and the final prediction is the sum of all the trees. A learning rate controls how much each tree is allowed to change the prediction, and a penalty on the size of the trees limits overfitting.

XGBoost can process categorical variables directly, so we passed them as categories. We set a high maximum number of trees and used early stopping, which ends the training when the validation log loss has not improved for 100 trees. The final model kept 176 trees. We chose a decision threshold of 0.3, because it gave almost the same F1-score as 0.25 with fewer false alarms.

On validation, XGBoost reached a ROC-AUC of 0.906 and an F1-score of 0.748. It performed better than the random forest and showed a smaller gap between training and validation. Its test scores were a ROC-AUC of 0.881 and an F1-score of 0.736. We also trained a second model with a fixed number of 300 trees and no early stopping, but it overfitted more and scored lower, so we kept the first one.

On the test set, XGBoost underestimates the revenue at risk by 21.0%. The test period (summer 2017) contains more cancellations than the periods used for training and tuning. Two more limits: we chose the hyperparameters by hand, and since the early stopping uses the validation set, its validation scores are slightly optimistic.

## CatBoost

Our goal was to predict cancellations using only information known when the booking is made, while keeping the group's shared preprocessing unchanged. The dataset has many categorical columns (country, market segment, room type, agent), so CatBoost was a practical choice. Most algorithms need every text column converted into dummy variables, whereas CatBoost reads categorical features directly once we list them. It uses an ordered encoding that prevents a booking from "seeing" its own answer, which avoids target leakage.

CatBoost builds small decision trees one after the other, and each new tree focuses on fixing the errors left by the previous ones. We kept the group's chronological split: the oldest 60% of the bookings for training, the next 20% for validation and the most recent 20% for the test, so the model always predicts the future from the past.

Our first run used depth 5, a learning rate of 0.3 and early stopping after 50 rounds without improvement, which stopped at 53 trees. At the default threshold of 0.5 it caught 63% of the cancellations (F1 0.709), which is too few for a hotel trying to manage its rooms. Lowering the threshold to 0.3 raised recall to 0.782 and F1 to 0.748. This matches the business reality that missing a cancellation costs more than a false alarm.

We then tested a second, manually chosen setup with depth 6, a learning rate of 0.08 and L2 regularization to control the overfitting. It kept 143 trees and gave a small but steady improvement on validation: F1 went from 0.748 to 0.755, PR-AUC from 0.849 to 0.853 and log loss from 0.367 to 0.364. On the test set, F1 also edged up from 0.747 to 0.753, so we kept this tuned version as our main CatBoost model.

Along the way we fixed a few technical issues. CatBoost rejected a pandas Index for the list of categories, so we converted it with list(cat_cols), and we added allow_writing_files = False to stop it from creating extra log folders. We also moved the KNN preprocessing onto copies of the data, so that it would not alter the shared dataset. Finally, early stopping uses the validation set, which makes the validation scores slightly optimistic, so we treated the test set as our only unbiased measure.

The tuned model still shows a gap between training (ROC-AUC 0.962) and test (ROC-AUC 0.885), so it partly memorises the training bookings and faces a seasonal shift in the most recent period. In hotel operations, at a threshold of 0.3, it catches about three out of four real cancellations, and about 75% of its warnings really cancel. Its ranking scores (ROC-AUC 0.885 and PR-AUC 0.844 on test) make it useful for targeting confirmation reminders. Its main limitation is that it underestimates the total revenue at risk by about 19.5% on test, so calibrating the probabilities would be a good next step.

## Weighted Soft Voting

After tuning our individual models, we built a weighted soft voting ensemble of our two strongest classifiers: the tuned CatBoost with a weight of 65% and XGBoost with a weight of 35%. Soft voting takes a weighted average of their predicted cancellation probabilities. We wanted to see whether blending the symmetric trees of CatBoost with the depth-wise trees of XGBoost would smooth out their individual errors. We gave CatBoost the higher weight by hand because it scored slightly better on validation.

We first tried scikit-learn's VotingClassifier, but it was too complicated for our setup. CatBoost takes the raw categorical columns while XGBoost needs pandas category types, and VotingClassifier gives a cloning error when it receives CatBoost's categorical parameter. So we used a simpler approach and averaged the .predict_proba() outputs directly. This also avoided retraining and made sure we combined the exact models we had validated.

We tested thresholds from 0.20 to 0.50 on validation. A threshold of 0.30 gave the best F1 for soft voting (0.756), just ahead of the tuned CatBoost and XGBoost (0.755 each), with a validation ROC-AUC of 0.909 and a Brier score of 0.120.

On the test set at a threshold of 0.30, soft voting reached an F1-score of 0.747 (ROC-AUC 0.886, Brier score 0.146). It catches about 74% of the cancellations with a precision of 75.5%, and it underestimates the revenue at risk by 20.0%. Compared directly with the tuned CatBoost alone, the gain is almost zero: the test ROC-AUC improves by only 0.001 (0.886 against 0.885), and the test F1 is slightly lower (0.747 against 0.753). Both models are gradient-boosted trees trained on the same features, so they tend to make similar errors, and keeping two models and two data formats adds complexity. Soft voting confirmed that our risk scores are stable, but a single tuned CatBoost is simpler and more practical to deploy in our final app.
