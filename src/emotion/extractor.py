from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


class TextDataset(Dataset):
    """Simple dataset containing raw texts for emotion extraction."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = list(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> str:
        return self.texts[index]


class EmotionFeatureExtractor:
    """Extract frozen GoEmotions probability vectors from text."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        max_length: int = 128,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name
            )
            .to(device)
        )

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.id_to_label = {
            int(label_id): label_name
            for label_id, label_name
            in self.model.config.id2label.items()
        }

        self.num_emotions = len(self.id_to_label)

    def extract_batch(
        self,
        texts: Sequence[str],
    ) -> torch.Tensor:
        """Extract emotion vectors for one batch of texts."""

        encoded_inputs = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded_inputs = {
            key: value.to(self.device)
            for key, value in encoded_inputs.items()
        }

        with torch.no_grad():
            logits = self.model(
                **encoded_inputs
            ).logits

            probabilities = torch.sigmoid(logits)

        return probabilities.cpu()

    def extract(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> torch.Tensor:
        """Extract emotion vectors for an entire text collection."""

        dataset = TextDataset(texts)

        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
        )

        emotion_batches = []

        for text_batch in data_loader:
            batch_probabilities = self.extract_batch(
                text_batch
            )

            emotion_batches.append(batch_probabilities)

        if not emotion_batches:
            return torch.empty(
                (0, self.num_emotions),
                dtype=torch.float32,
            )

        return torch.cat(
            emotion_batches,
            dim=0,
        )