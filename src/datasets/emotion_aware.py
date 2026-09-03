from collections.abc import Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class EmotionAwareClaimDataset(Dataset):
    """Dataset containing tokenized claims and emotion features."""

    def __init__(
        self,
        examples: Sequence[dict],
        emotion_features: torch.Tensor,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ) -> None:
        if len(examples) != len(emotion_features):
            raise ValueError(
                "Number of examples and emotion feature rows "
                "must be identical."
            )

        if emotion_features.ndim != 2:
            raise ValueError(
                "Emotion features must be a 2D tensor."
            )

        self.examples = list(examples)
        self.emotion_features = emotion_features.float()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]

        encoded = self.tokenizer(
            example["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded[
                "attention_mask"
            ].squeeze(0),
            "emotion_features": self.emotion_features[
                index
            ],
            "labels": torch.tensor(
                example["label"],
                dtype=torch.long,
            ),
        }