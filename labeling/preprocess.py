"""Historical preprocessing filters; paths parameterized for portability."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("raw", nargs="?", default="data/raw.jsonl")
parser.add_argument("--output")
args = parser.parse_args()
path = Path(args.raw)
output = Path(args.output) if args.output else path.parent / "clean.parquet"

df = pd.read_json(path, lines=True)
print(f"Исходный размер: {len(df):,}")
print("\nРаспределение relevance:")
print(df["relevance"].value_counts())

df = df[df["relevance"] == 1].copy()
print(f"После relevance == 1: {len(df):,}")
df = df.dropna(subset=["question", "answer"])

for col in ["question", "answer"]:
    df[col] = (
        df[col].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

df = df[
    (df["question"].str.len() > 0) &
    (df["answer"].str.len() > 0)
]
df = df[
    df["question"].str.contains(r"[а-яё]", case=False) &
    df["answer"].str.contains(r"[а-яё]", case=False)
]
df = df[
    (df["question"].str.len() <= 1500) &
    (df["answer"].str.len() <= 1500)
]
df = df.drop_duplicates(subset=["question", "answer"])
df = df.reset_index(drop=True)
df.insert(0, "id", df.index)

output.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(output, index=False)
print(f"\nИтоговый размер: {len(df):,}")
print(f"Сохранено в {output}")
print("\nСлучайные примеры:")
print(df.sample(min(10, len(df))).to_string(index=False))
