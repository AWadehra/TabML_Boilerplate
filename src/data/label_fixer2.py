"""Simple version of label_fixer.py: look at charts, fix labels in Excel.

1. python src/data/label_fixer2.py cluster
     data/map.html     charts, only for looking
     data/review.xlsx  fill in new_category / new_code here:
                         sheet "clusters" = a whole cluster at once
                         sheet "rows"     = one row (beats the cluster), or x in "exclude"
2. python src/data/label_fixer2.py apply
     data/fixed.xlsx   your table + new_category, new_code, status

If you fill in only the category or only the code, the other one keeps its old value.
Do not sort, add or delete rows in the input file between the two steps.
"""
import html
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_distances

# ---- settings ----
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
INPUT_FILE = DATA_DIR / "input.xlsx"    # TODO: your Excel file, first sheet, headers in row 1
COMMENT_COLUMN = "comment"              # TODO
CATEGORY_COLUMN = "category"            # TODO
CODE_COLUMN = "code"                    # TODO
COMPANY_COLUMN = "company"              # TODO: "" if you have none
TRADE_FEATURE_COLUMNS = []              # TODO: only shown next to each row
DISTANCE_THRESHOLD = 0.5                # lower = more, tighter clusters
MIN_CLUSTER_SIZE = 5                    # smaller clusters become leftovers (cluster 0)

REVIEW_FILE = DATA_DIR / "review.xlsx"
MAP_FILE = DATA_DIR / "map.html"
FIXED_FILE = DATA_DIR / "fixed.xlsx"


# ---- Excel in and out ----
def read_excel(path, sheet=0):
    """Only truly empty cells count as empty, so a code like 'NA' survives."""
    return pd.read_excel(path, sheet_name=sheet, dtype=object,
                         keep_default_na=False, na_values=[""])


def read_input():
    df = read_excel(INPUT_FILE)
    df.columns = [str(c).strip() for c in df.columns]
    df.index = range(2, len(df) + 2)    # index = Excel row number
    wanted = [COMMENT_COLUMN, CATEGORY_COLUMN, CODE_COLUMN, *TRADE_FEATURE_COLUMNS]
    missing = [c for c in wanted + [COMPANY_COLUMN] if c and c not in df.columns]
    if missing:
        sys.exit(f"Columns not found: {missing}\nColumns in the file: {list(df.columns)}")
    return df


def as_text(column):
    return column.map(lambda v: "" if pd.isna(v) else str(v).strip()).astype(object)


def save_excel(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                wide = column[0].value in ("examples", "top_words", COMMENT_COLUMN, "comment")
                sheet.column_dimensions[column[0].column_letter].width = 60 if wide else 18
                for cell in column:
                    if cell.data_type == "f":    # a comment starting with "=" is not a formula
                        cell.data_type = "s"
    print(f"Wrote {path}")


# ---- comments ----
MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
         r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
DATES = rf"\b\d+[./-]\d+[./-]\d+\b|\b\d{{1,2}}[ .-]?{MONTH}\b(?:[ ,.-]*\d{{2,4}}\b)?"
LEGAL_FORM = r"(?:[\s,.]+(?:ltd|limited|inc|corp|co|llc|plc|gmbh|ag|sa|se|nv|bv|group)\.?)+$"


def names_pattern(names):
    """Finds any of the names as whole words. Names under 3 characters are skipped."""
    names = sorted({n for n in names if len(n) >= 3}, key=len, reverse=True)
    if not names:
        return re.compile(r"(?!)")    # matches nothing
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")


def clean_comments(df):
    """Lowercase, then remove company names, dates, numbers and punctuation."""
    comments = as_text(df[COMMENT_COLUMN]).str.lower()
    companies = as_text(df[COMPANY_COLUMN]).str.lower() if COMPANY_COLUMN else [""] * len(df)
    all_names = names_pattern(companies)
    cleaned = []
    for comment, company in zip(comments, companies):
        # "siemens ag" is removed everywhere, "siemens" only in that company's own rows
        for names in (all_names, names_pattern([re.sub(LEGAL_FORM, "", company)])):
            comment = names.sub(" ", comment)
        comment = re.sub(DATES, " ", comment)
        cleaned.append(" ".join(re.sub(r"[\d\W_]+", " ", comment).split()))
    return pd.Series(cleaned, index=df.index, dtype=object)


def comment_distances(texts):
    """Average of word-based and character-based cosine distance."""
    words = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    distances = (cosine_distances(words.fit_transform(texts))
                 + cosine_distances(chars.fit_transform(texts))) / 2
    np.fill_diagonal(distances, 0)
    return distances.clip(min=0)


def top_words(texts):
    """The 5 words that appear in the most comments of a cluster."""
    words = pd.Series([w for t in texts for w in set(t.split()) if len(w) > 3], dtype=object)
    return ", ".join(words.value_counts().index[:5])


# ---- 1. cluster ----
def cluster():
    if REVIEW_FILE.exists():
        sys.exit(f"{REVIEW_FILE} already exists and may contain your labels.\n"
                 "Rename or delete it first if you want to start again.")
    df = read_input()
    cleaned = clean_comments(df)
    used = cleaned[cleaned != ""]
    if len(used) < 5:
        sys.exit("Fewer than 5 usable comments. Check COMMENT_COLUMN.")

    print(f"Comparing {len(used)} comments...")
    distances = comment_distances(used.tolist())
    tree = linkage(squareform(distances, checks=False), method="average")
    found = pd.Series(fcluster(tree, t=DISTANCE_THRESHOLD, criterion="distance"), used.index)
    sizes = found.value_counts()
    number = {old: i for i, old in enumerate(sizes[sizes >= MIN_CLUSTER_SIZE].index, start=1)}
    if not number:
        sys.exit("No clusters found. Try a higher DISTANCE_THRESHOLD.")

    rows = pd.DataFrame({"row": df.index, "cluster": 0, "comment": df[COMMENT_COLUMN],
                         "old_category": df[CATEGORY_COLUMN], "old_code": df[CODE_COLUMN],
                         "new_category": None, "new_code": None, "exclude": None})
    rows.loc[used.index, "cluster"] = [number.get(c, 0) for c in found]
    for name in TRADE_FEATURE_COLUMNS:
        rows[name] = df[name]

    summary = []
    for c in number.values():
        part = rows[rows["cluster"] == c]
        codes = as_text(part["old_code"]).value_counts()
        summary.append({"cluster": c, "size": len(part), "new_category": None, "new_code": None,
                        "most_common_old_code": codes.index[0],
                        "percent_with_that_code": round(100 * codes.iloc[0] / len(part)),
                        "top_words": top_words(cleaned[part.index]),
                        "examples": "\n".join(as_text(part["comment"]).unique()[:3])})

    print("Drawing the charts...")
    save_charts(rows, used.index, distances)
    in_order = rows.sort_values("cluster", key=lambda c: c.replace(0, len(rows)), kind="stable")
    save_excel(REVIEW_FILE, {"clusters": pd.DataFrame(summary), "rows": in_order})
    print(f"{len(number)} clusters, {(rows['cluster'] == 0).sum()} leftover rows (cluster 0).")


def save_charts(rows, used, distances):
    names = rows["cluster"].map(lambda c: f"Cluster {c}" if c else "Leftovers")
    order = [f"Cluster {c}" for c in range(1, rows["cluster"].max() + 1)]
    old_code = as_text(rows["old_code"]).replace("", "(blank)")

    xy = TSNE(metric="precomputed", init="random", random_state=42,
              perplexity=min(30, (len(used) - 1) / 3)).fit_transform(distances)
    dots = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1], "cluster": names[used], "row": used,
        "comment": ["<br>".join(textwrap.wrap(html.escape(c[:500]), 70))
                    for c in as_text(rows.loc[used, "comment"])],
        "label": [html.escape(f"{a} / {b}") for a, b in
                  zip(as_text(rows.loc[used, "old_category"]), old_code[used])]})
    scatter = px.scatter(dots, x="x", y="y", color="cluster", height=700,
                         custom_data=["comment", "label", "cluster", "row"],
                         category_orders={"cluster": order + ["Leftovers"]},
                         color_discrete_map={"Leftovers": "#c8c8c8"},
                         title="Similar comments are close together")
    scatter.update_traces(hovertemplate="%{customdata[0]}<br><br>Old label: %{customdata[1]}<br>"
                                        "%{customdata[2]}, Excel row %{customdata[3]}"
                                        "<extra></extra>")
    scatter.update_xaxes(visible=False)
    scatter.update_yaxes(visible=False)

    counts = (pd.DataFrame({"cluster": names, "old code": old_code})[rows["cluster"] > 0]
              .value_counts().reset_index(name="rows"))
    bars = px.bar(counts, x="cluster", y="rows", color="old code", height=500,
                  category_orders={"cluster": order},
                  title="Old codes per cluster (mixed bars may contain wrong labels)")

    MAP_FILE.write_text('<!DOCTYPE html><meta charset="utf-8"><title>Comment clusters</title>'
                        + scatter.to_html(full_html=False, include_plotlyjs=True)
                        + bars.to_html(full_html=False, include_plotlyjs=False),
                        encoding="utf-8")
    print(f"Wrote {MAP_FILE}")


# ---- 2. apply ----
def apply():
    if not REVIEW_FILE.exists():
        sys.exit(f"{REVIEW_FILE} not found. Run the cluster command first.")
    df = read_input()
    clash = [c for c in ("new_category", "new_code", "status") if c in df.columns]
    if clash:
        sys.exit(f"The input already has the columns {clash}. Rename them there first.")
    clusters = read_excel(REVIEW_FILE, "clusters").set_index("cluster")
    rows = read_excel(REVIEW_FILE, "rows").set_index("row").sort_index()
    if (list(rows.index) != list(df.index)
            or list(as_text(rows["old_code"])) != list(as_text(df[CODE_COLUMN]))):
        sys.exit("The rows in review.xlsx do not match the input file. "
                 "Were rows added, deleted or sorted, or the old codes changed?")
    rows.index = df.index

    row_has_label = rows[["new_category", "new_code"]].notna().any(axis=1)
    checked = pd.Series(False, index=df.index)
    result = df.copy()
    for new, old in (("new_category", CATEGORY_COLUMN), ("new_code", CODE_COLUMN)):
        label = rows[new].where(row_has_label, rows["cluster"].map(clusters[new]))
        result[new] = label.where(label.notna(), df[old])
        checked |= label.notna()

    excluded = rows["exclude"].notna()
    result["status"] = np.where(excluded, "excluded", np.where(checked, "checked", "not checked"))
    for new in ("new_category", "new_code"):
        result[new] = result[new].astype(object).where(~excluded, None)
    save_excel(FIXED_FILE, {"fixed": result})
    print(result["status"].value_counts().to_string())


if __name__ == "__main__":
    commands = {"cluster": cluster, "apply": apply}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("Usage: python label_fixer2.py cluster   or   python label_fixer2.py apply")
    try:
        commands[sys.argv[1]]()
    except PermissionError as error:
        sys.exit(f"Cannot open {error.filename}. Close it in Excel and try again.")
