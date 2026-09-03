import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from transformers.modeling_outputs import (
    SequenceClassifierOutput,
)


class EmotionAwareRoBERTaClassifier(nn.Module):
    """RoBERTa classifier using explicit emotion features."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        num_emotions: int = 28,
        dropout_probability: float = 0.1,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_labels = num_labels
        self.num_emotions = num_emotions

        self.roberta = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.roberta.config.hidden_size

        self.dropout = nn.Dropout(
            dropout_probability
        )

        self.classifier = nn.Linear(
            hidden_size + num_emotions,
            num_labels,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        emotion_features: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> SequenceClassifierOutput:
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        cls_embedding = outputs.last_hidden_state[:, 0, :]

        fused_features = torch.cat(
            [
                cls_embedding,
                emotion_features,
            ],
            dim=1,
        )

        fused_features = self.dropout(fused_features)
        logits = self.classifier(fused_features)
        
        loss = None
        
        if labels is not None:
            loss = F.cross_entropy(
                logits,
                labels,
            )
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )