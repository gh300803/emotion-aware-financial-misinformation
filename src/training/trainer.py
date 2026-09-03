from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer

from src.evaluation.metrics import compute_classification_metrics


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Move all tensor values in a batch to the selected device."""

    return {
        key: value.to(device)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def train_one_epoch(
    model: nn.Module,
    data_loader: Iterable[dict[str, torch.Tensor]],
    optimizer: Optimizer,
    device: torch.device,
    scheduler: Any | None = None,
    max_grad_norm: float = 1.0,
) -> float:
    """Train a model for one complete epoch."""

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be greater than zero.")

    model.train()

    total_loss = 0.0
    total_examples = 0

    for batch in data_loader:
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        model_inputs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }

        if "emotion_features" in batch:
            model_inputs["emotion_features"] = batch[
                "emotion_features"
            ]

        outputs = model(**model_inputs)

        loss = outputs.loss

        if loss is None:
            raise RuntimeError(
                "The model did not return a training loss."
            )

        loss.backward()

        clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        batch_size = batch["labels"].size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

    if total_examples == 0:
        raise ValueError("The training DataLoader was empty.")

    return total_loss / total_examples


def evaluate_model(
    model: nn.Module,
    data_loader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model over an entire dataset."""

    model.eval()

    total_loss = 0.0
    total_examples = 0

    true_labels: list[int] = []
    predicted_labels: list[int] = []

    with torch.no_grad():
        for batch in data_loader:
            batch = move_batch_to_device(batch, device)

            model_inputs = {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"],
                "labels": batch["labels"],
            }

            if "emotion_features" in batch:
                model_inputs["emotion_features"] = batch[
                    "emotion_features"
                ]

            outputs = model(**model_inputs)

            if outputs.loss is None:
                raise RuntimeError(
                    "The model did not return an evaluation loss."
                )

            predictions = outputs.logits.argmax(dim=1)
            batch_size = batch["labels"].size(0)

            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

            true_labels.extend(
                batch["labels"].cpu().tolist()
            )
            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    if total_examples == 0:
        raise ValueError("The evaluation DataLoader was empty.")

    metrics = compute_classification_metrics(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
    )

    metrics["loss"] = total_loss / total_examples
    metrics["true_labels"] = true_labels
    metrics["predicted_labels"] = predicted_labels

    return metrics