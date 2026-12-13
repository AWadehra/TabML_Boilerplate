"""Fix the data you already have: load it, clean text, prepare the label,
and split into features (X) / label (y) and into train / test."""
import pandas as pd


def load_data(path: str, date_column: str) -> pd.DataFrame:
    """Read the CSV and sort it by date (oldest first)."""
    df = pd.read_csv(path)
    df[date_column] = pd.to_datetime(df[date_column])
    return df.sort_values(date_column).reset_index(drop=True)


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Trim spaces and lowercase every text column, so 'xyz.ABC ' == 'xyz.abc'."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip().str.lower()
    return df


def fix_labels(df: pd.DataFrame, label_columns: list, separator: str) -> pd.DataFrame:
    """Make every label column use one separator: 'a & b' -> 'a|b'.
    Also removes spaces around each label ('a | b' -> 'a|b')."""
    df = df.copy()
    for col in label_columns:
        labels = df[col].str.replace("&", separator, regex=False)
        df[col] = split_labels(labels, separator).str.join(separator)
    return df


def split_labels(series: pd.Series, separator: str) -> pd.Series:
    """'a|b|c' -> ['a', 'b', 'c'] for every row. Empty cells stay empty."""
    return series.str.split(separator, regex=False).apply(
        lambda labels: [x.strip() for x in labels] if isinstance(labels, list) else labels)


def prepare_target(df: pd.DataFrame, target: str, separator: str) -> pd.DataFrame:
    """Keep only the last label when a cell has several ('a|b' -> 'b'),
    and drop rows that have no label."""
    df = df.dropna(subset=[target]).copy()
    df[target] = split_labels(df[target].astype(str), separator).str[-1]
    return df.reset_index(drop=True)


def split_X_y(df: pd.DataFrame, target: str, date_column: str, drop_columns: list):
    X = df.drop(columns=[target, date_column, *drop_columns])
    y = df[target]
    return X, y


def time_split(X: pd.DataFrame, y: pd.Series, test_size: float):
    """Rows are sorted by date, so the last `test_size` share is the most recent.
    Train on the past, test on the future - like the model will be used."""
    cut = int(len(X) * (1 - test_size))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
