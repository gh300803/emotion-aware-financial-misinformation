from typing import Any

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class TokenizedTextDataset(Dataset):
    """Tokenize text-classification examples for transformer models."""

    def __init__(
        self,
        examples: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ) -> None:
        if not examples:
            raise ValueError("The examples list cannot be empty.")

        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")

        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]

        text = example.get("text")
        label = example.get("label")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Example {index} contains a missing or empty text field."
            )

        if not isinstance(label, int):
            raise ValueError(
                f"Example {index} contains an invalid label: {label!r}"
            )

        encoding = self.tokenizer(
            text.strip(),
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )

        encoding["labels"] = label

        return encoding