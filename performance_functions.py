from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.calibration import CalibrationDisplay
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from matplotlib import pyplot as plt
from numpy import np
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



def plot_confusions(y_true, prob, thresholds, suptitle):
    """One confusion matrix per (label, threshold) pair."""
    fig, axes = plt.subplots(1, len(thresholds), figsize=(6 * len(thresholds), 5))
    axes = np.atleast_1d(axes)
    for ax, (label, thr_) in zip(axes, thresholds.items()):
        cm = confusion_matrix(y_true, (prob >= thr_).astype(int))
        ConfusionMatrixDisplay(cm, display_labels=["Not cancelled", "Cancelled"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{label} ({thr_:.2f})")
        ax.grid(False)
    plt.suptitle(suptitle)
    plt.tight_layout(); plt.show()


def plot_roc_pr(y_true, probs, suptitle=None):
    """ROC and Precision-Recall curves for one or several models ({label: probabilities})."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for label, p in probs.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_true, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rc, pr, label=f"{label} (AP={average_precision_score(y_true, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    axes[0].legend(); axes[1].legend()
    if suptitle:
        plt.suptitle(suptitle)
    plt.tight_layout(); plt.show()


def plot_calibration(y_true, probs, title="Calibration curve (test set)"):
    """Calibration curve for one or several models ({label: probabilities})."""
    plt.figure(figsize=(6, 6))
    for label, p in probs.items():
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=label)
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed cancel rate")
    plt.title(title); plt.legend(); plt.show()