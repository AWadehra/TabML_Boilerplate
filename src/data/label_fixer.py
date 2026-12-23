"""Fix wrong labels in an Excel table by reviewing clusters of similar comments.

    python src/data/label_fixer.py cluster    -> data/review.html
    python src/data/label_fixer.py apply      -> data/fixed.xlsx
    python src/data/label_fixer.py suggest    -> data/fixed.xlsx + data/suggestions.html

How to use it:
1. Fill in the settings below and run `cluster`.
2. Open review.html, fix labels, click Save. The browser puts labels.csv in your
   Downloads folder: move it to LABELS_FILE, or point LABELS_FILE at Downloads.
3. Run `apply`, then `suggest`. Open suggestions.html, fix labels, click Save,
   move labels.csv again, and repeat from `apply` as often as you like.

Good to know:
- Rows are identified by their Excel row number. Do not sort, add or delete rows
  in the input file between steps.
- A page only knows the decisions that were in labels.csv when it was created.
  Run `cluster` again before you go back to review.html after using suggestions.html.
- The input file is never changed. The first sheet is used, with headers in row 1.
"""
import argparse
import json
import math
import re
import sys
from copy import copy
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- settings ---
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

INPUT_FILE = DATA_DIR / "input.xlsx"    # TODO: your Excel file (.xlsx)
COMMENT_COLUMN = "comment"              # TODO
CATEGORY_COLUMN = "category"            # TODO
CODE_COLUMN = "code"                    # TODO
COMPANY_COLUMN = "company"              # TODO: "" if you have none
TRADE_FEATURE_COLUMNS = []              # TODO: e.g. ["currency", "amount"]
DISTANCE_THRESHOLD = 0.5                # lower = more, tighter clusters
MIN_CLUSTER_SIZE = 5                    # smaller clusters go to "Leftovers"

LABELS_FILE = DATA_DIR / "labels.csv"   # e.g. Path("/mnt/c/Users/you/Downloads/labels.csv")
REVIEW_FILE = DATA_DIR / "review.html"
SUGGESTIONS_FILE = DATA_DIR / "suggestions.html"
FIXED_FILE = DATA_DIR / "fixed.xlsx"
SEED = 42
# -----------------------------------------------------------------------------

NEW_COLUMNS = ["new_category", "new_code", "status"]
LEFTOVERS = 0  # group number of the leftovers


# ------------------------------------------------------- reading the files ---
def text(value) -> str:
    """Any Excel cell as clean text: None -> '', 101.0 -> '101'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, date):  # also true for datetime
        return value.strftime("%Y-%m-%d")
    return str(value).strip()


def read_sheet(path: Path) -> pd.DataFrame:
    """First sheet as a table. The index is the Excel row number (first data row = 2)."""
    rows = list(load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))
    if len(rows) < 2:
        sys.exit(f"{path} has no data rows on its first sheet.")
    df = pd.DataFrame(rows[1:], columns=[text(h) for h in rows[0]],
                      index=range(2, len(rows) + 1), dtype=object)
    return df.dropna(how="all")


def load_table():
    """Returns the raw table and `t`: comment, category, code and company as text."""
    if not INPUT_FILE.exists():
        sys.exit(f"Input file not found: {INPUT_FILE}\nSet INPUT_FILE at the top of the script.")
    df = read_sheet(INPUT_FILE)

    needed = [COMMENT_COLUMN, CATEGORY_COLUMN, CODE_COLUMN, *TRADE_FEATURE_COLUMNS]
    if COMPANY_COLUMN:
        needed.append(COMPANY_COLUMN)
    columns = list(df.columns)
    for name in needed:
        if columns.count(name) != 1:
            sys.exit(f"Column '{name}' appears {columns.count(name)} times in {INPUT_FILE.name}, "
                     f"expected once.\nColumns found: {columns}")
    clash = [c for c in NEW_COLUMNS if c in columns]
    if clash:
        sys.exit(f"The input already has the column(s) {clash}, which this script adds. "
                 "Rename them in the input file first.")

    t = pd.DataFrame({
        "comment": [text(v) for v in df[COMMENT_COLUMN]],
        "category": [text(v) for v in df[CATEGORY_COLUMN]],
        "code": [text(v) for v in df[CODE_COLUMN]],
        "company": [text(v) for v in df[COMPANY_COLUMN]] if COMPANY_COLUMN else "",
    }, index=df.index)
    return df, t


def load_decisions(t: pd.DataFrame) -> dict:
    """labels.csv as {row number: {category, code, excluded}}. Empty if there is no file."""
    if not LABELS_FILE.exists():
        return {}
    table = pd.read_csv(LABELS_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = {"row", "category", "code", "excluded"} - set(table.columns)
    if missing:
        sys.exit(f"{LABELS_FILE} is missing the column(s) {sorted(missing)}. "
                 "Was it changed in another program?")
    known_rows = set(t.index)
    decisions = {}
    for row, category, code, excluded in zip(
            table["row"], table["category"], table["code"], table["excluded"]):
        if not row.strip().isdigit() or int(row) not in known_rows:
            sys.exit(f"{LABELS_FILE} contains row '{row}', which is not in {INPUT_FILE.name}. "
                     "Is it from a different input file?")
        if excluded.strip().lower() == "true":
            decisions[int(row)] = {"category": "", "code": "", "excluded": True}
        elif category.strip() and code.strip():
            decisions[int(row)] = {"category": category.strip(), "code": code.strip(),
                                   "excluded": False}
        else:
            print(f"Ignored row {row} in {LABELS_FILE.name}: category or code is empty.")
    print(f"Loaded {len(decisions)} earlier decisions from {LABELS_FILE}")
    return decisions


# ------------------------------------------------------- cleaning comments ---
MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
         r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
DATES = re.compile(
    r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b"                                         # 31.01.2024
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?[\s.-]*{MONTH}\b\.?(?:[\s,.-]*\d{{2,4}}\b)?"    # 31 jan 2024
    rf"|\b{MONTH}\b\.?[\s,.-]*\d{{1,4}}(?:st|nd|rd|th)?\b(?:[\s,]+\d{{4}}\b)?")    # jan 31, 2024
NUMBERS = re.compile(r"\d+(?:[.,:/]\d+)*(?:(?:st|nd|rd|th|k|m|mn|bn)\b)?")
LEGAL_FORM = re.compile(
    r"(?:[\s,.]+(?:ltd|limited|inc|incorporated|corp|corporation|co|company|llc|llp|lp|plc|"
    r"gmbh|ag|kg|se|sa|sas|sarl|spa|srl|nv|bv|ab|as|oyj?|holdings?|group)\.?)+$")


def names_pattern(names):
    """Regex that finds any of the names as whole words. Names under 3 characters are skipped."""
    names = sorted({n for n in names if len(n) >= 3}, key=len, reverse=True)
    if not names:
        return None
    parts = [r"\s+".join(re.escape(word) for word in n.split()) for n in names]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


def clean_comments(t: pd.DataFrame) -> pd.Series:
    """Lowercase and remove company names, dates, numbers and punctuation.

    Every full company name is removed from all comments. The short form without
    'Ltd', 'AG' etc. is only removed from that company's own rows, because short
    forms can be normal words ('Target Corp' -> 'target').
    """
    companies = t["company"].str.lower()
    all_names = names_pattern(companies)
    cleaned = []
    for comment, company in zip(t["comment"], companies):
        comment = comment.lower()
        own_short_name = names_pattern([LEGAL_FORM.sub("", company)])
        for pattern in (all_names, own_short_name, DATES, NUMBERS):
            if pattern is not None:
                comment = pattern.sub(" ", comment)
        cleaned.append(" ".join(re.sub(r"[^\w\s]|_", " ", comment).split()))
    return pd.Series(cleaned, index=t.index, dtype=object)


# ------------------------------------------------------ similarity and map ---
def word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")


def char_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))


def comment_distances(texts: list) -> np.ndarray:
    """Average of the word-based and the character-based cosine distance."""
    distances = (cosine_distances(word_tfidf().fit_transform(texts))
                 + cosine_distances(char_tfidf().fit_transform(texts))) / 2
    distances = np.clip((distances + distances.T) / 2, 0, None)
    np.fill_diagonal(distances, 0)
    return distances


def map_positions(distances: np.ndarray, rows) -> dict:
    """2D t-SNE position per row, scaled to 0..1. Similar comments end up close together."""
    if len(distances) < 5:
        return {}
    tsne = TSNE(n_components=2, metric="precomputed", init="random",
                perplexity=min(30, (len(distances) - 1) / 3), random_state=SEED)
    xy = tsne.fit_transform(distances)
    low, high = xy.min(axis=0), xy.max(axis=0)
    xy = (xy - low) / np.maximum(high - low, 1e-9)
    return {int(row): (round(float(x), 4), round(float(y), 4)) for row, (x, y) in zip(rows, xy)}


def top_words(cleaned: pd.Series, group: pd.Series, n: int = 5) -> dict:
    """The n most typical words per group."""
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", stop_words="english")
    try:
        matrix = vectorizer.fit_transform(cleaned.tolist()).tocsr()
    except ValueError:  # no usable words at all
        return {}
    words = vectorizer.get_feature_names_out()
    result = {}
    for g in group.unique():
        weights = np.asarray(matrix[np.flatnonzero(group.to_numpy() == g)].mean(axis=0)).ravel()
        best = weights.argsort()[::-1][:n]
        result[int(g)] = [str(words[i]) for i in best if weights[i] > 0]
    return result


# ---------------------------------------------------------------- 1. cluster ---
def print_threshold_table(tree: np.ndarray, codes: list):
    print("\nthreshold  clusters  leftover rows  same old code")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        frame = pd.DataFrame({"code": codes,
                              "cluster": fcluster(tree, t=threshold, criterion="distance")})
        size = frame.groupby("cluster")["code"].transform("size")
        kept = frame[size >= MIN_CLUSTER_SIZE]
        same = total = 0
        for _, codes_here in kept[kept["code"] != ""].groupby("cluster")["code"]:
            n = len(codes_here)
            if n > 1:
                counts = codes_here.value_counts().to_numpy()
                same += (counts * (counts - 1)).sum() / (n - 1)
                total += n
        share = f"{same / total:.0%}" if total else "-"
        print(f"{threshold:>9}  {kept['cluster'].nunique():>8}  {len(frame) - len(kept):>13}"
              f"  {share:>13}")
    print("'same old code': for an average clustered row, the share of the other rows in its\n"
          "cluster with the same old code. Rows without a comment are not counted here.\n")


def cluster():
    df, t = load_table()
    decisions = load_decisions(t)
    cleaned = clean_comments(t)
    used = cleaned[cleaned != ""]
    if len(used) < 5:
        sys.exit("Fewer than 5 comments have text left after cleaning. Check COMMENT_COLUMN.")

    print(f"Comparing {len(used)} comments ({len(t) - len(used)} are empty after cleaning)...")
    distances = comment_distances(used.tolist())
    tree = linkage(squareform(distances, checks=False), method="average")
    print_threshold_table(tree, t.loc[used.index, "code"].tolist())

    found = fcluster(tree, t=DISTANCE_THRESHOLD, criterion="distance")
    sizes = pd.Series(found).value_counts()
    big = sizes[sizes >= MIN_CLUSTER_SIZE].index
    number = {int(old): new for new, old in enumerate(big, start=1)}  # 1 = biggest
    group = pd.Series(LEFTOVERS, index=t.index)
    group.loc[used.index] = [number.get(int(c), LEFTOVERS) for c in found]

    print("Drawing the map...")
    names = {g: f"Cluster {g}" for g in number.values()}
    if (group == LEFTOVERS).any():
        names[LEFTOVERS] = "Leftovers"
    write_page(REVIEW_FILE, "review", "Review clusters", df, t, group, names,
               top_words(cleaned, group), map_positions(distances, used.index), decisions)
    print(f"{len(number)} clusters at threshold {DISTANCE_THRESHOLD}, "
          f"{(group == LEFTOVERS).sum()} rows in leftovers.")
    print(f"Open this in your browser: {REVIEW_FILE}")


# ------------------------------------------------------------------ 2. apply ---
def cell_converter(column: pd.Series):
    """Turns label text back into the type used in Excel, so 101 does not become '101'."""
    originals = {text(v): v for v in column if text(v)}
    all_numbers = all(isinstance(v, (int, float)) for v in originals.values())

    def convert(label: str):
        if not label:
            return None
        if label in originals:
            return originals[label]
        if originals and all_numbers and re.fullmatch(r"[1-9]\d*", label):
            return int(label)
        return label
    return convert


def write_fixed(df: pd.DataFrame, t: pd.DataFrame, decisions: dict, agreed: set):
    """Copy of the input workbook plus new_category, new_code and status."""
    workbook = load_workbook(INPUT_FILE)
    sheet = workbook.worksheets[0]
    last = max(c.column for line in sheet.iter_rows() for c in line if c.value is not None)
    for i, name in enumerate(NEW_COLUMNS, start=1):
        cell = sheet.cell(row=1, column=last + i, value=name)
        cell._style = copy(sheet.cell(row=1, column=last)._style)

    to_category, to_code = cell_converter(df[CATEGORY_COLUMN]), cell_converter(df[CODE_COLUMN])
    statuses = []
    for row, old_category, old_code in zip(t.index, t["category"], t["code"]):
        decision = decisions.get(row)
        if decision is None:
            category, code = old_category, old_code
            status = "agreed" if row in agreed else "not checked"
        else:
            category, code = decision["category"], decision["code"]
            status = "excluded" if decision["excluded"] else "checked"
        for i, value in enumerate([to_category(category), to_code(code), status], start=1):
            sheet.cell(row=row, column=last + i, value=value)
        statuses.append(status)
    workbook.save(FIXED_FILE)
    print(f"Wrote {FIXED_FILE}")
    print(pd.Series(statuses).value_counts().to_string())


def previously_agreed(t: pd.DataFrame) -> set:
    """Rows that an earlier `suggest` marked as agreed, if the row is still the same."""
    if not FIXED_FILE.exists():
        return set()
    fixed = read_sheet(FIXED_FILE)
    if any(list(fixed.columns).count(c) != 1
           for c in ["status", COMMENT_COLUMN, CATEGORY_COLUMN, CODE_COLUMN]):
        return set()
    now = dict(zip(t.index, zip(t["comment"], t["category"], t["code"])))
    return {row for row, status, *old in zip(fixed.index, fixed["status"], fixed[COMMENT_COLUMN],
                                             fixed[CATEGORY_COLUMN], fixed[CODE_COLUMN])
            if status == "agreed" and now.get(row) == tuple(text(v) for v in old)}


def apply():
    df, t = load_table()
    decisions = load_decisions(t)
    if not decisions:
        sys.exit(f"No decisions found in {LABELS_FILE}.\nClick Save in review.html and move "
                 "labels.csv there, or change LABELS_FILE.")
    write_fixed(df, t, decisions, previously_agreed(t))


# ---------------------------------------------------------------- 3. suggest ---
def model_features(df: pd.DataFrame, cleaned: pd.Series):
    """Comment TF-IDF plus trade features (numbers scaled, everything else one-hot)."""
    blocks = [word_tfidf().fit_transform(cleaned), char_tfidf().fit_transform(cleaned)]
    for name in TRADE_FEATURE_COLUMNS:
        values = pd.Series([text(v) for v in df[name]], index=df.index, dtype=object)
        numbers = pd.to_numeric(values.where(values != ""), errors="coerce")
        if numbers.notna().any() and numbers.notna().equals(values != ""):
            numbers = numbers.fillna(numbers.median()).to_numpy(dtype=float).reshape(-1, 1)
            blocks.append(csr_matrix(StandardScaler().fit_transform(numbers)))
        else:
            blocks.append(OneHotEncoder().fit_transform(values.to_numpy().reshape(-1, 1)))
    return hstack(blocks).tocsr()


def suggest():
    df, t = load_table()
    decisions = load_decisions(t)
    train = [row for row, d in decisions.items() if not d["excluded"]]
    pairs = sorted({(decisions[r]["category"], decisions[r]["code"]) for r in train})
    if len(pairs) < 2:
        sys.exit("The model needs at least 2 different labels to learn from. "
                 f"Found {len(pairs)} in {LABELS_FILE}.")
    unchecked = [row for row in t.index if row not in decisions]
    if not unchecked:
        sys.exit("Every row already has a decision, so there is nothing to suggest.")

    # Category and code are predicted together: every (category, code) pair is one class.
    cleaned = clean_comments(t)
    features = model_features(df, cleaned)
    pair_number = {pair: i for i, pair in enumerate(pairs)}
    y = np.array([pair_number[decisions[r]["category"], decisions[r]["code"]] for r in train])
    print(f"Training on {len(train)} labelled rows with {len(pairs)} different labels...")
    model = LogisticRegression(C=10, max_iter=5000)
    model.fit(features[t.index.get_indexer(train)], y)
    probabilities = model.predict_proba(features[t.index.get_indexer(unchecked)])

    agreed, suggestions = set(), {}
    for row, p in zip(unchecked, probabilities):
        pair = pairs[int(model.classes_[p.argmax()])]
        if pair == (t.at[row, "category"], t.at[row, "code"]):
            agreed.add(row)
        else:
            suggestions[row] = (*pair, round(float(p.max()), 4))
    write_fixed(df, t, decisions, agreed)
    print(f"\nThe model agrees with {len(agreed)} old labels and disagrees with "
          f"{len(suggestions)}.\nIt can only suggest labels you have already used.")
    if not suggestions:
        print(f"No disagreements, so {SUGGESTIONS_FILE.name} was not written.")
        return

    # One group per suggested label, biggest group first, highest confidence first.
    rows = sorted(suggestions, key=lambda r: -suggestions[r][2])
    label = pd.Series([pair_number[suggestions[r][:2]] for r in rows], index=rows)
    number = {int(old): new for new, old in enumerate(label.value_counts().index, start=1)}
    group = label.map(number)
    names = {new: " / ".join(pairs[old]) for old, new in number.items()}
    with_text = [r for r in rows if cleaned[r]]
    positions = {}
    if len(with_text) >= 5:
        print("Drawing the map...")
        positions = map_positions(comment_distances(cleaned.loc[with_text].tolist()), with_text)
    write_page(SUGGESTIONS_FILE, "suggest", "Review suggestions", df.loc[rows], t, group, names,
               top_words(cleaned.loc[rows], group), positions, decisions, suggestions)
    print(f"Open this in your browser: {SUGGESTIONS_FILE}")


# --------------------------------------------------------------- the web page ---
def write_page(path, mode, title, df, t, group, names, words, positions, decisions,
               suggestions=None):
    """Put the rows of `df` into the page template. The page needs no internet."""
    features = [[text(v) for v in df[c]] for c in TRADE_FEATURE_COLUMNS]
    rows = []
    for i, row in enumerate(df.index):
        x, y = positions.get(row, (None, None))
        category, code, confidence = (suggestions or {}).get(row, ("", "", None))
        rows.append({
            "row": int(row), "group": int(group[row]), "x": x, "y": y,
            "comment": t.at[row, "comment"],
            "category": t.at[row, "category"], "code": t.at[row, "code"],
            "features": [column[i] for column in features],
            "newCategory": category, "newCode": code, "confidence": confidence,
        })
    order = sorted(names, key=lambda g: (g == LEFTOVERS, g))  # leftovers last
    data = {
        "mode": mode, "labelsFile": LABELS_FILE.name, "featureNames": TRADE_FEATURE_COLUMNS,
        "rows": rows, "decisions": decisions,
        "groups": [{"id": g, "name": names[g], "words": words.get(g, [])} for g in order],
        "categories": sorted(set(t["category"]) - {""}), "codes": sorted(set(t["code"]) - {""}),
    }
    # "<" is escaped so that a comment containing "</script>" cannot break the page.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    path.write_text(PAGE.replace("__TITLE__", title).replace("__DATA__", payload),
                    encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column; background: #f9f9f9;
         color: #191919; font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: #fff;
           border-bottom: 1px solid #e7e7e7; }
  h1 { font-size: 16px; margin: 0; }
  h2 { font-size: 15px; margin: 0; }
  .muted { color: #666; }
  .space { flex: 1; }
  button, select, input { font: inherit; }
  button { padding: 4px 10px; border: 1px solid #c2c2c2; border-radius: 5px; background: #fff;
           cursor: pointer; }
  button:hover:enabled { background: #f0f0f0; }
  button:disabled { color: #999; cursor: default; }
  button.primary { background: #2370cd; border-color: #2370cd; color: #fff; }
  button.primary:hover:enabled { background: #1b64be; }
  button.primary:disabled { background: #b6c9e0; border-color: #b6c9e0; }
  select, input[type=text], input[type=search] { padding: 4px 6px; border: 1px solid #c2c2c2;
           border-radius: 5px; max-width: 220px; }
  main { flex: 1; display: flex; min-height: 0; }
  #list { width: 290px; overflow-y: auto; background: #fff; border-right: 1px solid #e7e7e7; }
  .group { display: block; width: 100%; text-align: left; border: 0; border-radius: 0;
           border-bottom: 1px solid #e7e7e7; padding: 8px 12px; }
  .group.current { background: #e3eefb; }
  .group .top { display: flex; align-items: center; gap: 6px; font-weight: 600; }
  .group .top .size { margin-left: auto; font-weight: 400; }
  .group .line { font-size: 12px; color: #666; overflow-wrap: anywhere; }
  .group .done { color: #006c10; font-weight: 600; }
  .dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
  #right { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  #mapbox { position: relative; height: 300px; flex: none; background: #fff;
            border-bottom: 1px solid #e7e7e7; }
  #map { width: 100%; height: 100%; display: block; }
  #tip { position: absolute; max-width: 360px; padding: 6px 9px; background: #fff;
         border: 1px solid #c2c2c2; border-radius: 5px; box-shadow: 0 2px 8px rgba(0,0,0,.15);
         font-size: 12px; pointer-events: none; overflow-wrap: anywhere; z-index: 5; }
  #panel { padding: 10px 14px; background: #fff; border-bottom: 1px solid #e7e7e7; }
  #panel > div { margin-top: 7px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  #counts { max-height: 84px; overflow-y: auto; }
  .chip { background: #efefef; border-radius: 10px; padding: 1px 9px; font-size: 12px; }
  .chip.common { background: #cce3fd; font-weight: 600; }
  #rows { flex: 1; overflow: auto; }
  table { border-collapse: collapse; width: 100%; background: #fff; }
  th { position: sticky; top: 0; background: #efefef; text-align: left; font-size: 12px;
       z-index: 2; white-space: nowrap; }
  th, td { padding: 6px 8px; border-bottom: 1px solid #e7e7e7; vertical-align: top; }
  td.comment { min-width: 260px; white-space: pre-wrap; overflow-wrap: anywhere; }
  td.actions { white-space: nowrap; }
  td.new { font-weight: 600; min-width: 110px; }
  tr.different { background: #fff4d6; }
  tr.excluded td { color: #999; }
  tr.excluded td.comment { text-decoration: line-through; }
  tr.focus { outline: 2px solid #2370cd; outline-offset: -2px; }
  .edit { display: flex; flex-direction: column; gap: 4px; align-items: flex-start;
          font-weight: 400; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span id="progress" class="muted"></span>
  <span class="space"></span>
  <input id="search" type="search" placeholder="Search comments">
  <button id="toggleMap">Hide map</button>
  <button id="undo">Undo</button>
  <button id="next">Next cluster</button>
  <button id="save" class="primary">Save</button>
</header>
<main>
  <nav id="list"></nav>
  <section id="right">
    <div id="mapbox"><canvas id="map"></canvas><div id="tip" hidden></div></div>
    <div id="panel"></div>
    <div id="rows"></div>
  </section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const SUGGEST = DATA.mode === "suggest";
const COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
                 "#ec4647"];                    // repeats after 8 clusters
const NEW = "__new__";
const $ = id => document.getElementById(id);

// ---- state -----------------------------------------------------------------
const decisions = new Map(Object.entries(DATA.decisions).map(([row, d]) => [Number(row), d]));
const unticked = new Set(DATA.rows.filter(r => r.group === 0).map(r => r.row)); // leftovers
const categories = new Set(DATA.categories);
const codes = new Set(DATA.codes);
const undoStack = [];
let unsaved = false;
let query = "";
let current = null;       // the open cluster
let bulk = null;          // the two dropdowns above the rows

for (const d of decisions.values()) remember(d);
for (const g of DATA.groups) {
  g.rows = DATA.rows.filter(r => r.group === g.id);
  g.counts = countCodes(g.rows);
  g.common = g.counts[0][0];
  if (!SUGGEST) {         // rows that differ from the most common old code come first
    g.rows = [...g.rows.filter(r => r.code !== g.common),
              ...g.rows.filter(r => r.code === g.common)];
  }
}
const groupById = new Map(DATA.groups.map(g => [g.id, g]));

// ---- small helpers -----------------------------------------------------------
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
function countCodes(rows) {
  const counts = new Map();
  for (const r of rows) counts.set(r.code, (counts.get(r.code) || 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1]);
}
function labelText(category, code) {
  return [category, code].filter(Boolean).join(" / ") || "(blank)";
}
function colour(g) {
  return g.id === 0 ? "#a8a8a8" : COLOURS[(g.id - 1) % COLOURS.length];
}
function remember(d) {
  if (d.category) categories.add(d.category);
  if (d.code) codes.add(d.code);
}
function isExcluded(r) {
  const d = decisions.get(r.row);
  return Boolean(d && d.excluded);
}
function shownRows() {
  if (!query) return current.rows;
  return DATA.rows.filter(r => r.comment.toLowerCase().includes(query));
}
function tickedRows() {
  return shownRows().filter(r => !unticked.has(r.row) && !isExcluded(r));
}

// A dropdown with an extra "type a new one" option.
function chooser(name, values, initial) {
  const sorted = [...values].sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
  const select = el("select", {title: name},
    el("option", {value: "", textContent: "Choose " + name}),
    ...sorted.map(v => el("option", {value: v, textContent: v})),
    el("option", {value: NEW, textContent: "Type a new one\u2026"}));
  const input = el("input", {type: "text", placeholder: "New " + name, hidden: true});
  select.value = values.has(initial) ? initial : "";
  select.onchange = () => {
    input.hidden = select.value !== NEW;
    if (!input.hidden) input.focus();
  };
  return {nodes: [select, input],
          get: () => select.value === NEW ? input.value.trim() : select.value};
}
function readLabel(categoryChooser, codeChooser) {
  const category = categoryChooser.get(), code = codeChooser.get();
  if (!category || !code) {
    alert("Please choose both a category and a code.");
    return null;
  }
  return {category, code, excluded: false};
}

// ---- changing decisions --------------------------------------------------------
// decision = null removes the decision. untick = true protects the row from "Apply to all".
function change(rows, decision, untick = false) {
  undoStack.push(rows.map(r => ({row: r.row, decision: decisions.get(r.row),
                                 unticked: unticked.has(r.row)})));
  for (const r of rows) {
    if (decision) decisions.set(r.row, {...decision}); else decisions.delete(r.row);
    if (untick) unticked.add(r.row);
  }
  if (decision) remember(decision);
  unsaved = true;
  refresh();
}
function undo() {
  const step = undoStack.pop();
  if (!step) return;
  for (const s of step) {
    if (s.decision) decisions.set(s.row, s.decision); else decisions.delete(s.row);
    if (s.unticked) unticked.add(s.row); else unticked.delete(s.row);
  }
  unsaved = true;
  const shown = new Set(shownRows().map(r => r.row));
  if (step.some(s => shown.has(s.row))) {
    refresh();
  } else {                // the change was in another cluster: show it
    const r = DATA.rows.find(x => x.row === step[0].row);
    openGroup(groupById.get(r.group));
  }
}
function applyToTicked() {
  const rows = tickedRows();
  const label = readLabel(bulk.category, bulk.code);
  if (!label) return;
  const overwritten = rows.filter(r => {
    const d = decisions.get(r.row);
    return d && (d.category !== label.category || d.code !== label.code);
  }).length;
  if (overwritten && !confirm(overwritten + " of these rows already have a different label " +
                              "from you. Replace it?")) return;
  change(rows, label);
}

// ---- drawing the page -------------------------------------------------------------
function openGroup(g, focusRow = null) {
  current = g;
  query = "";
  $("search").value = "";
  buildPanel();
  refresh();
  $("rows").scrollTop = 0;
  const button = document.querySelector(".group.current");
  if (button) button.scrollIntoView({block: "nearest"});
  if (focusRow !== null) {
    const line = document.querySelector(`tr[data-row="${focusRow}"]`);
    if (line) { line.classList.add("focus"); line.scrollIntoView({block: "center"}); }
  }
}
function buildPanel() {
  const first = SUGGEST && !query ? current.rows[0] : {newCategory: "", newCode: ""};
  bulk = {category: chooser("category", categories, first.newCategory),
          code: chooser("code", codes, first.newCode)};
  const shown = shownRows();
  const common = query ? null : current.common;
  $("panel").replaceChildren(
    el("h2", {textContent: query ? `Search results for "${query}"` : current.name}),
    el("div", {id: "counts"}, el("span", {className: "muted", textContent: "Old codes:"}),
      ...countCodes(shown).map(([code, n]) => el("span", {
        className: code === common ? "chip common" : "chip",
        textContent: `${code || "(blank)"}: ${n}`}))),
    el("div", {}, ...bulk.category.nodes, ...bulk.code.nodes,
      el("button", {id: "apply", className: "primary", onclick: applyToTicked}),
      el("button", {textContent: "Tick all", onclick: () => tickAll(true)}),
      el("button", {textContent: "Untick all", onclick: () => tickAll(false)})));
}
function tickAll(on) {
  for (const r of shownRows()) if (on) unticked.delete(r.row); else unticked.add(r.row);
  refresh();
}
function refresh() {
  drawList();
  drawRows();
  drawMap();
  updateButtons();
}
function updateButtons() {
  const n = tickedRows().length;
  $("apply").textContent = `Apply to all ticked rows (${n})`;
  $("apply").disabled = n === 0;
  $("undo").disabled = undoStack.length === 0;
  $("next").disabled = DATA.groups.indexOf(current) === DATA.groups.length - 1;
  $("save").textContent = "Save " + DATA.labelsFile + (unsaved ? " *" : "");
  const done = DATA.rows.filter(r => decisions.has(r.row)).length;
  $("progress").textContent = `${done} of ${DATA.rows.length} rows done` +
    (SUGGEST ? `, ${decisions.size} decisions in total` : "");
}
function drawList() {
  const top = $("list").scrollTop;
  $("list").replaceChildren(...DATA.groups.map(g => {
    const done = g.rows.filter(r => decisions.has(r.row)).length;
    const dot = el("span", {className: "dot"});
    dot.style.background = colour(g);
    return el("button", {className: "group" + (g === current && !query ? " current" : ""),
                         onclick: () => openGroup(g)},
      el("div", {className: "top"}, dot, el("span", {textContent: g.name}),
        el("span", {className: "size", textContent: g.rows.length + " rows"})),
      el("div", {className: "line", textContent: g.words.join(", ")}),
      el("div", {className: "line", textContent: "Most common old code: " +
        (g.common || "(blank)")}),
      el("div", {className: done === g.rows.length ? "line done" : "line",
        textContent: done === g.rows.length ? "\u2713 Labelled"
          : done ? `${done} of ${g.rows.length} labelled` : "Not labelled"}));
  }));
  $("list").scrollTop = top;
}
function drawRows() {
  const top = $("rows").scrollTop;
  const rows = shownRows();
  const names = ["", "Row", ...(query ? ["Cluster"] : []),
                 ...(SUGGEST ? ["Confidence", "Suggested label"] : []),
                 "Comment", "Old category", "Old code", ...DATA.featureNames, "New label", ""];
  $("rows").replaceChildren(
    rows.length ? el("table", {},
      el("thead", {}, el("tr", {}, ...names.map(n => el("th", {textContent: n})))),
      el("tbody", {}, ...rows.map(drawRow)))
    : el("p", {className: "muted", textContent: "No comments found.", style: "padding: 0 14px"}));
  $("rows").scrollTop = top;
}
function drawRow(r) {
  const g = groupById.get(r.group);
  const d = decisions.get(r.row);
  const excluded = isExcluded(r);
  const cell = (value, className = "") => el("td", {textContent: value, className});
  const tick = el("input", {type: "checkbox", checked: !unticked.has(r.row) && !excluded,
                            disabled: excluded});
  tick.onchange = () => {
    if (tick.checked) unticked.delete(r.row); else unticked.add(r.row);
    updateButtons();
  };
  const newCell = cell(!d ? "" : excluded ? "Excluded" : labelText(d.category, d.code), "new");
  const actions = el("td", {className: "actions"},
    el("button", {textContent: "Change", onclick: () => editRow(r, newCell)}), " ",
    el("button", {textContent: excluded ? "Include" : "Exclude",
      onclick: () => change([r], excluded ? null
                                          : {category: "", code: "", excluded: true})}));
  if (d && !excluded) {
    actions.append(" ", el("button", {textContent: "Clear", title: "Remove my label",
                                      onclick: () => change([r], null)}));
  }
  const line = el("tr", {},
    el("td", {}, tick), cell(r.row), ...(query ? [cell(g.name)] : []),
    ...(SUGGEST ? [cell(Math.round(r.confidence * 100) + "%"),
                   cell(labelText(r.newCategory, r.newCode))] : []),
    cell(r.comment, "comment"), cell(r.category), cell(r.code),
    ...r.features.map(f => cell(f)), newCell, actions);
  line.dataset.row = r.row;
  if (!SUGGEST && r.code !== g.common) line.classList.add("different");
  if (excluded) line.classList.add("excluded");
  return line;
}
function editRow(r, cell) {
  const d = decisions.get(r.row);
  const start = d && !d.excluded ? d : r;       // my label, otherwise the old label
  const category = chooser("category", categories, start.category);
  const code = chooser("code", codes, start.code);
  const set = () => {
    const label = readLabel(category, code);
    if (label) change([r], label, true);        // unticked, so "Apply to all" keeps it
  };
  cell.replaceChildren(el("div", {className: "edit"}, ...category.nodes, ...code.nodes,
    el("div", {}, el("button", {className: "primary", textContent: "Set", onclick: set}), " ",
      el("button", {textContent: "Cancel", onclick: drawRows}))));
}

// ---- map ----------------------------------------------------------------------------
const dots = DATA.rows.filter(r => r.x !== null);
if (!dots.length) { $("mapbox").hidden = true; $("toggleMap").hidden = true; }
function dotPosition(r) {
  const margin = 14, box = $("map");
  return [margin + r.x * (box.clientWidth - 2 * margin),
          margin + r.y * (box.clientHeight - 2 * margin)];
}
function drawMap() {
  const canvas = $("map"), scale = window.devicePixelRatio || 1;
  if ($("mapbox").hidden) return;
  canvas.width = canvas.clientWidth * scale;
  canvas.height = canvas.clientHeight * scale;
  const pen = canvas.getContext("2d");
  pen.scale(scale, scale);
  const shown = new Set(shownRows().map(r => r.row));
  for (const active of [false, true]) {         // the open cluster is drawn on top
    for (const r of dots) {
      if (shown.has(r.row) !== active) continue;
      const [x, y] = dotPosition(r);
      pen.globalAlpha = active ? 1 : 0.4;
      pen.beginPath();
      pen.arc(x, y, active ? 5.5 : 3.5, 0, 2 * Math.PI);
      pen.fillStyle = colour(groupById.get(r.group));
      pen.fill();
      if (active) { pen.lineWidth = 1.5; pen.strokeStyle = "#191919"; pen.stroke(); }
    }
  }
}
function dotAt(event) {
  let best = null, bestDistance = 10;           // within 10 pixels
  for (const r of dots) {
    const [x, y] = dotPosition(r);
    const distance = Math.hypot(x - event.offsetX, y - event.offsetY);
    if (distance < bestDistance) { best = r; bestDistance = distance; }
  }
  return best;
}
$("map").onmousemove = event => {
  const r = dotAt(event), tip = $("tip"), box = $("mapbox");
  $("map").style.cursor = r ? "pointer" : "default";
  tip.hidden = !r;
  if (!r) return;
  const comment = r.comment.length > 300 ? r.comment.slice(0, 300) + "\u2026" : r.comment;
  tip.replaceChildren(el("div", {textContent: comment}),
    el("div", {className: "muted", textContent: "Old label: " + labelText(r.category, r.code)}),
    el("div", {className: "muted", textContent: (SUGGEST ? "Suggested: " : "") +
      groupById.get(r.group).name}));
  tip.style.left = Math.max(0, Math.min(event.offsetX + 14,
                                        box.clientWidth - tip.offsetWidth - 4)) + "px";
  tip.style.top = Math.max(0, Math.min(event.offsetY + 14,
                                       box.clientHeight - tip.offsetHeight - 4)) + "px";
};
$("map").onmouseleave = () => { $("tip").hidden = true; };
$("map").onclick = event => {
  const r = dotAt(event);
  if (r) openGroup(groupById.get(r.group), r.row);
};

// ---- header buttons --------------------------------------------------------------------
function save() {
  const quote = v => /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  const lines = [...decisions].sort((a, b) => a[0] - b[0]).map(([row, d]) =>
    [row, quote(d.category), quote(d.code), d.excluded].join(","));
  const csv = "\ufeff" + ["row,category,code,excluded", ...lines].join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  const link = el("a", {href: url, download: DATA.labelsFile});
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  unsaved = false;
  updateButtons();
}
$("save").onclick = save;
$("undo").onclick = undo;
$("next").onclick = () => openGroup(DATA.groups[DATA.groups.indexOf(current) + 1]);
$("toggleMap").onclick = () => {
  $("mapbox").hidden = !$("mapbox").hidden;
  $("toggleMap").textContent = $("mapbox").hidden ? "Show map" : "Hide map";
  drawMap();
};
let searchTimer = null;
$("search").oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    query = $("search").value.trim().toLowerCase();
    buildPanel();
    refresh();
    $("rows").scrollTop = 0;
  }, 250);
};
document.onkeydown = event => {
  const typing = event.target.matches("input[type=text], input[type=search]");
  if ((event.ctrlKey || event.metaKey) && event.key === "z" && !typing) {
    event.preventDefault();
    undo();
  }
};
window.onresize = drawMap;
window.addEventListener("beforeunload", event => {
  if (unsaved) { event.preventDefault(); event.returnValue = ""; }
});

openGroup(DATA.groups[0]);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fix wrong labels by reviewing comment clusters.")
    parser.add_argument("command", choices=["cluster", "apply", "suggest"])
    command = parser.parse_args().command
    try:
        {"cluster": cluster, "apply": apply, "suggest": suggest}[command]()
    except PermissionError as error:
        sys.exit(f"Cannot open {error.filename}. Is it open in Excel? Close it and try again.")
