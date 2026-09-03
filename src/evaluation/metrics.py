from typing import Any, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    label_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics for the labels present in the evaluation data."""

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "true_labels and predicted_labels must have the same length."
        )

    if len(true_labels) == 0:
        raise ValueError("Cannot compute metrics from empty label sequences.")
        
    if label_ids is None:
        label_ids = sorted(set(true_labels) | set(predicted_labels))

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=label_ids,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=label_ids,
            average="weighted",
            zero_division=0,
        )
    )

    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=label_ids,
            average=None,
            zero_division=0,
        )
    )

    per_class = {
        int(label_id): {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
        for label_id, precision, recall, f1, support in zip(
            label_ids,
            class_precision,
            class_recall,
            class_f1,
            class_support,
        )
    }

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=label_ids,
    )

    return {
        "accuracy": float(
            accuracy_score(true_labels, predicted_labels)
        ),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }