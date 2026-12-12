from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.calibration import CalibrationDisplay
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from matplotlib import pyplot as plt
import numpy as np
# Functions of the performance for the classification model 
def base_classif_perf(y_true, y_proba, threshold=0.5 ,positive_label = 1 ) -> None:
    """
    Evaluate the performance of the classification model with threshold.
    Recall shows out of all the real cancellations how many did the model catch.
    Precision shows when the model says it will cancel how often is it right.

    """ 
    y_pred = (y_proba >= threshold).astype(int) 
    print("Accuracy : {:.3f}".format(metrics.accuracy_score(y_true, y_pred)))
    print("Recall : {:.3f}".format(metrics.recall_score(y_true, y_pred, pos_label=positive_label)))
    print("Precision : {:.3f}".format(metrics.precision_score(y_true, y_pred, pos_label=positive_label)))
    print("F1 score : {:.3f}".format(metrics.f1_score(y_true, y_pred, pos_label=positive_label)))
    return 

def proba_perf(y_true, y_proba, value) -> None:
    """
    Threshold-free evaluation of predicted probabilities.
    ROC-AUC / PR-AUC: does the model rank risky bookings above safe ones?
    Brier / Log loss: are the probabilities honest? (lower = better)
    Revenue: expected revenue at risk vs revenue actually lost.
    """
    pred_rev = (y_proba * value).sum()
    actual_rev = (y_true * value).sum()
    print("ROC-AUC   : {:.3f}".format(roc_auc_score(y_true, y_proba)))
    print("PR-AUC    : {:.3f}".format(average_precision_score(y_true, y_proba)))
    print("Brier     : {:.3f}".format(brier_score_loss(y_true, y_proba)))
    print("Log loss  : {:.3f}".format(log_loss(y_true, y_proba)))
    print("Predicted revenue at risk : {:,.0f}".format(pred_rev))
    print("Actual lost revenue       : {:,.0f}".format(actual_rev))
    print("Error : {:+.1f}%".format(100 * (pred_rev - actual_rev) / actual_rev))
