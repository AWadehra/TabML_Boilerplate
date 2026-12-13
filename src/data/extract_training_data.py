"""Get the raw data into one table and save it to data/processed/.

Your notebooks already produce data/processed/training_dataset.csv. When you
move that code out of the notebooks, the part that READS and COMBINES the raw
sources goes here.
"""
import pandas as pd


def extract(output_path: str = "data/processed/training_dataset.csv") -> pd.DataFrame:
    # TODO: replace with your own loading/combining code from the notebooks
    raise NotImplementedError("Move the raw-data loading code from your notebooks here.")


if __name__ == "__main__":
    extract()
