import json
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


LABEL_TO_ID = {
    "false": 0,
    "true": 1,
    "NEI": 2,
}

ID_TO_LABEL = {label_id: label for label, label_id in LABEL_TO_ID.items()}


class FINFACTDataset(Dataset):
    """PyTorch dataset for the claim-only FIN-FACT classification task."""

    def __init__(self, json_path: str | Path) -> None:
        self.json_path = Path(json_path)

        if not self.json_path.exists():
            raise FileNotFoundError(
                f"FIN-FACT file was not found: {self.json_path.resolve()}"
            )

        with self.json_path.open("r", encoding="utf-8") as file:
            records = json.load(file)

        if not isinstance(records, list):
            raise ValueError(
                "Expected the FIN-FACT JSON file to contain a list of records."
            )

        self.examples: list[dict[str, Any]] = []

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Record {index} is not a JSON object.")

            claim = record.get("claim")
            label_name = record.get("label")

            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(f"Record {index} has a missing or empty claim.")

            if label_name not in LABEL_TO_ID:
                raise ValueError(
                    f"Record {index} contains an unknown label: {label_name!r}"
                )

            self.examples.append(
                {
                    "id": index,
                    "text": claim.strip(),
                    "label": LABEL_TO_ID[label_name],
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]