from hashlib import sha256
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset


LABEL_TO_ID = {
    "misinformation": 0,
    "real": 1,
}

PERTURBATION_FILES = {
    "causal": "causal_gold_label.csv",
    "flipping": "flipping_gold_label.csv",
    "numerical": "numerical_gold_label.csv",
    "sentiment": "sentiment_gold_label.csv",
}


def _clean_text(value: object) -> str:
    """Convert a value to a clean string."""
    return str(value).strip()


def _create_article_key(row: pd.Series) -> str:
    """
    Create a stable identifier for an original article.

    Articles are considered identical when Ticker, Title and Summary match.
    """
    identity = "||".join(
        [
            _clean_text(row["Ticker"]),
            _clean_text(row["Title"]),
            _clean_text(row["Summary"]),
        ]
    )

    return sha256(identity.encode("utf-8")).hexdigest()


def _combine_title_and_body(title: object, body: object) -> str:
    """Create the text supplied to the classifier."""
    title_text = _clean_text(title)
    body_text = _clean_text(body)

    return f"{title_text}\n\n{body_text}"


class RFCBenchDataset(Dataset):
    """
    Binary classification dataset constructed from RFCBench.

    Each unique original article produces one real sample. Each unique
    article-perturbation pair produces one misinformation sample.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"RFCBench directory does not exist: {self.data_dir}"
            )

        self.examples = self._build_examples()

    def _load_data(self) -> pd.DataFrame:
        """Load and combine the four RFCBench perturbation subsets."""
        dataframes = []

        for perturbation_type, filename in PERTURBATION_FILES.items():
            file_path = self.data_dir / filename

            if not file_path.exists():
                raise FileNotFoundError(
                    f"Missing RFCBench file: {file_path}"
                )

            dataframe = pd.read_csv(file_path)
            dataframe["perturbation_type"] = perturbation_type
            dataframes.append(dataframe)

        combined = pd.concat(dataframes, ignore_index=True)

        required_columns = {
            "Ticker",
            "Title",
            "Summary",
            "Date",
            "Link",
            "misinformation",
            "perturbation_type",
        }

        missing_columns = required_columns - set(combined.columns)

        if missing_columns:
            raise ValueError(
                "RFCBench is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        combined["article_key"] = combined.apply(
            _create_article_key,
            axis=1,
        )

        return combined

    def _build_examples(self) -> list[dict]:
        """Clean RFCBench and construct real and misinformation samples."""
        dataframe = self._load_data()

        # Remove the seven duplicate article-perturbation pairs identified
        # during dataset exploration.
        dataframe = dataframe.drop_duplicates(
            subset=["article_key", "perturbation_type"],
            keep="first",
        ).reset_index(drop=True)

        examples = []

        # One real sample for every unique original article.
        real_articles = dataframe.drop_duplicates(
            subset=["article_key"],
            keep="first",
        )

        for _, row in real_articles.iterrows():
            examples.append(
                {
                    "id": f"rfcbench_real_{len(examples):06d}",
                    "text": _combine_title_and_body(
                        row["Title"],
                        row["Summary"],
                    ),
                    "label": LABEL_TO_ID["real"],
                    "label_name": "real",
                    "article_key": row["article_key"],
                    "perturbation_type": "real",
                    "ticker": _clean_text(row["Ticker"]),
                    "date": _clean_text(row["Date"]),
                    "link": _clean_text(row["Link"]),
                }
            )

        # One misinformation sample for each unique perturbation.
        for _, row in dataframe.iterrows():
            examples.append(
                {
                    "id": (
                        f"rfcbench_{row['perturbation_type']}_"
                        f"{len(examples):06d}"
                    ),
                    "text": _combine_title_and_body(
                        row["Title"],
                        row["misinformation"],
                    ),
                    "label": LABEL_TO_ID["misinformation"],
                    "label_name": "misinformation",
                    "article_key": row["article_key"],
                    "perturbation_type": row["perturbation_type"],
                    "ticker": _clean_text(row["Ticker"]),
                    "date": _clean_text(row["Date"]),
                    "link": _clean_text(row["Link"]),
                }
            )

        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]