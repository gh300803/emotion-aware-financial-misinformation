from torch import Tensor, nn
from transformers import AutoModelForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


class RoBERTaBaselineClassifier(nn.Module):
    """RoBERTa model for financial misinformation classification."""

    def __init__(
        self,
        model_name: str = "FacebookAI/roberta-base",
        num_labels: int = 3,
    ) -> None:
        super().__init__()

        if num_labels <= 1:
            raise ValueError("num_labels must be greater than 1.")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Tensor | None = None,
    ) -> SequenceClassifierOutput:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )