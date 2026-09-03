import json
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.model_selection import GroupShuffleSplit, train_test_split


def create_stratified_splits(
    examples: list[dict[str, Any]],
    train_size: float = 0.70,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Create reproducible stratified train, validation and test splits."""

    total_size = train_size + validation_size + test_size

    if abs(total_size - 1.0) > 1e-9:
        raise ValueError(
            "train_size, validation_size and test_size must sum to 1.0."
        )

    labels = [example["label"] for example in examples]

    train_examples, temporary_examples = train_test_split(
        examples,
        train_size=train_size,
        random_state=random_state,
        shuffle=True,
        stratify=labels,
    )

    temporary_labels = [example["label"] for example in temporary_examples]

    relative_test_size = test_size / (validation_size + test_size)

    validation_examples, test_examples = train_test_split(
        temporary_examples,
        test_size=relative_test_size,
        random_state=random_state,
        shuffle=True,
        stratify=temporary_labels,
    )

    return {
        "train": train_examples,
        "validation": validation_examples,
        "test": test_examples,
    }


def create_grouped_splits(
    examples: list[dict[str, Any]],
    group_key: str = "article_key",
    train_size: float = 0.70,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """
    Create reproducible train, validation and test splits while keeping
    every group entirely within one split.
    """

    total_size = train_size + validation_size + test_size

    if abs(total_size - 1.0) > 1e-9:
        raise ValueError(
            "train_size, validation_size and test_size must sum to 1.0."
        )

    if not examples:
        raise ValueError("examples must not be empty.")

    for example in examples:
        if group_key not in example:
            raise KeyError(
                f"Every example must contain the group key '{group_key}'."
            )

    groups = [str(example[group_key]) for example in examples]

    # First split: 70% of article groups for training,
    # 30% temporarily reserved for validation and testing.
    train_splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=train_size,
        random_state=random_state,
    )

    train_indices, temporary_indices = next(
        train_splitter.split(
            X=examples,
            groups=groups,
        )
    )

    temporary_examples = [
        examples[index]
        for index in temporary_indices
    ]

    temporary_groups = [
        groups[index]
        for index in temporary_indices
    ]

    # Split the remaining 30% equally into validation and test.
    relative_test_size = test_size / (validation_size + test_size)

    validation_test_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_test_size,
        random_state=random_state,
    )

    validation_relative_indices, test_relative_indices = next(
        validation_test_splitter.split(
            X=temporary_examples,
            groups=temporary_groups,
        )
    )

    validation_examples = [
        temporary_examples[index]
        for index in validation_relative_indices
    ]

    test_examples = [
        temporary_examples[index]
        for index in test_relative_indices
    ]

    train_examples = [
        examples[index]
        for index in train_indices
    ]

    return {
        "train": train_examples,
        "validation": validation_examples,
        "test": test_examples,
    }
    

def save_splits(
    splits: dict[str, list[dict[str, Any]]],
    output_directory: str | Path,
) -> None:
    """Save each split as an individual JSON file."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    for split_name, examples in splits.items():
        output_path = output_directory / f"{split_name}.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(examples, file, indent=2, ensure_ascii=False)


def describe_splits(
    splits: dict[str, list[dict[str, Any]]],
) -> None:
    """Print the size and label distribution of every split."""

    for split_name, examples in splits.items():
        label_counts = Counter(example["label"] for example in examples)

        print(f"\n{split_name.upper()}")
        print("-" * 30)
        print("Size:", len(examples))
        print("Label counts:", dict(sorted(label_counts.items())))