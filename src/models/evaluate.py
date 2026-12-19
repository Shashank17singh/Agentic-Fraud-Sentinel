import gzip
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone

import pandas as pd

# pyrefly: ignore [missing-import]
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

RESULTS_DIR = "data/model_results"
DATASET = "IEEE-CIS train_transaction + train_identity (590,540 rows)"


def _git_commit() -> str:
    """Return the short commit the code ran from, or "unknown" outside a Git checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def select_threshold(Y_val, Y_prob):
    """
    Pick the probability cut with the best F1 on validation data.

    Call this on validation predictions only. Choosing it on the test set would
    leak the test labels into the reported metrics.

    Args:
        Y_val (pd.Series/np.ndarray): The validation labels.
        Y_prob (np.ndarray): The predicted fraud probabilities for those rows.

    Returns:
        float: The chosen threshold.
    """
    precisions, recalls, thresholds = precision_recall_curve(Y_val, Y_prob)
    f1 = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
    return float(thresholds[f1.argmax()])


def evaluate_model(model, X_test, Y_test, threshold=0.5, model_name="model"):
    """
    Evaluate a trained model against a test set.

    Computes various classification metrics including AUC-ROC, AUC-PR,
    Precision, Recall, F1 score, and the Confusion Matrix based on the
    provided decision threshold.

    Args:
        model: The trained scikit-learn compatible model.
        X_test (pd.DataFrame): The test features.
        Y_test (pd.Series/array): The true test labels.
        threshold (float): The probability threshold for classification (default 0.5).
        model_name (str): Identifier for the model being evaluated.

    Returns:
        dict: A dictionary containing the computed metrics.
    """

    Y_prob = model.predict_proba(X_test)[:, 1]

    Y_pred = (Y_prob >= threshold).astype(int)

    auc_roc = roc_auc_score(Y_test, Y_prob)

    auc_pr = average_precision_score(Y_test, Y_prob)

    precision = precision_score(Y_test, Y_pred, zero_division=0)

    recall = recall_score(Y_test, Y_pred, zero_division=0)

    f1 = f1_score(Y_test, Y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(Y_test, Y_pred).ravel()
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    results = {
        "model_name": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "dataset": DATASET,
        "params": {
            k: v
            for k, v in model.get_params().items()
            if isinstance(v, (int, float, str, bool)) or v is None
        },
        "threshold": threshold,
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }

    print(f"\n{'=' * 45}")
    print(f"  {model_name}")
    print(f"{'=' * 45}")
    print(f"  AUC-ROC:            {auc_roc:.4f}")
    print(f"  AUC-PR:             {auc_pr:.4f}")
    print(f"  Precision:          {precision:.4f}")
    print(f"  Recall:             {recall:.4f}")
    print(f"  F1:                 {f1:.4f}")
    print(f"  False positive rate:{false_positive_rate:.4f}")
    print("  Confusion matrix:")
    print(f"    TP={tp:,}  FP={fp:,}")
    print(f"    FN={fn:,}  TN={tn:,}")
    print(f"{'=' * 45}\n")

    return results


def _results_log():
    plain = os.path.join(RESULTS_DIR, "model_log.json")
    if os.path.exists(plain):
        return plain, open
    compressed = plain + ".gz"
    if os.path.exists(compressed):
        return compressed, gzip.open
    return plain, open


def log_results(results: dict):
    """
    Append evaluation results to a JSON log file.

    Creates the file and directory if they do not exist.

    Args:
        results (dict): The dictionary of evaluation results to log.
    """

    os.makedirs(RESULTS_DIR, exist_ok=True)

    log_path, open_log = _results_log()
    if os.path.exists(log_path):
        with open_log(log_path, "rt", encoding="utf-8") as f:
            log = json.load(f)
    else:
        log = []
    log.append(results)

    with tempfile.NamedTemporaryFile(dir=RESULTS_DIR, delete=False) as temp:
        pending = temp.name
    try:
        with open_log(pending, "wt", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
        os.replace(pending, log_path)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)

    print(f"Results logged to {log_path}")


def compare_runs():
    """
    Read the model evaluation log and return it as a DataFrame for comparison.

    Also prints a formatted summary to the console.

    Returns:
        pd.DataFrame or None: The logged results, or None if no log exists.
    """
    log_path, open_log = _results_log()

    if not os.path.exists(log_path):
        print("No runs logged yet")
        return

    with open_log(log_path, "rt", encoding="utf-8") as f:
        log = json.load(f)

    df = pd.DataFrame(log)[
        [
            "model_name",
            "auc_roc",
            "auc_pr",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "timestamp",
        ]
    ]

    print(df.to_string(index=False))

    return df


# pyrefly: ignore [missing-import]
