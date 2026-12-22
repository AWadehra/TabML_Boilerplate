"""Model report: one HTML page per saved model. Press Run in your editor.

Give it a run folder (every .joblib in it is evaluated) or one .joblib file.
It rebuilds the test set (newest rows, same steps as training) and writes
    <run folder>/evaluator/<model>.html   one report per model
    <run folder>/evaluator/index.html     all models side by side
The HTML files work offline: plotly is embedded in each one.

Each report has:
- overall metrics: accuracy, balanced accuracy, precision / recall / F1 (macro + weighted)
- per-class metrics: precision, recall, F1, sample counts
- charts: confusion matrix, ROC curves, precision-recall curves, threshold analysis
- confidence: top 10 most confident classes, average confidence, calibration
- prediction explorer: every test row, sortable and filterable
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# ---- settings: edit these --------------------------------------------------
MODEL_PATH = "outputs/runs/first_try"   # TODO: a run folder, or one .joblib file
CONFIG_PATH = None      # None = config.yaml in the run folder, else the project config.yaml
FEATURES_PATH = None    # None = data.features_path from the config
MIN_PREDICTIONS = 5     # a class needs this many test predictions to be in the top 10 ranking
OPEN_BROWSER = True     # open index.html when done
# ----------------------------------------------------------------------------

import html
import webbrowser

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from plotly.offline import get_plotlyjs
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_curve)
from sklearn.preprocessing import label_binarize

from src.data.preprocessing import (clean_text, fix_labels, load_data, prepare_target,
                                    split_X_y, time_split)

THRESHOLD_TABLE = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


# ============================================================================
# 1. Test data
# ============================================================================

def load_test_set(cfg: dict, features_path: str):
    """Rebuild the test set exactly like training does.
    If your train.py loads or splits differently, copy that code here:
    the report is only correct if these are the same rows the model was tested on.

    Returns: rows   = the full test rows (incl. date / ID columns, for the explorer)
             X_test = the model's input columns
             y_test = the true labels
    """
    d = cfg["data"]
    df = load_data(features_path, d["date_column"])
    df = clean_text(df)
    df = fix_labels(df, d["label_columns"], d["label_separator"])
    df = prepare_target(df, d["target"], d["label_separator"])
    X, y = split_X_y(df, d["target"], d["date_column"], d["drop_columns"])
    _, X_test, _, y_test = time_split(X, y, cfg["split"]["test_size"])
    rows = df.loc[X_test.index]
    return rows, X_test, y_test


# ============================================================================
# 2. Numbers
# ============================================================================

def overall_metrics(y_true, y_pred, conf) -> dict:
    m = {
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        m[f"precision_{avg}"], m[f"recall_{avg}"], m[f"f1_{avg}"] = p, r, f
    m["avg_confidence"] = conf.mean()
    m["ece"] = calibration_bins(conf, y_true == y_pred)[1]
    return m


def per_class_table(y_true, y_pred, labels) -> pd.DataFrame:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    n_pred = pd.Series(y_pred).value_counts()
    table = pd.DataFrame({
        "class": labels, "precision": p, "recall": r, "f1": f,
        "support (true rows)": support,
        "predicted rows": [int(n_pred.get(c, 0)) for c in labels],
    })
    return table.sort_values("support (true rows)", ascending=False)


def calibration_bins(conf, correct, n_bins: int = 10):
    """Group predictions by confidence (0-0.1, 0.1-0.2, ...). In each group,
    compare how confident the model was with how often it was right.
    ECE = the average gap, weighted by group size (0 = perfect)."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            bins.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(mask.sum()),
                         "avg_confidence": conf[mask].mean(), "accuracy": correct[mask].mean()})
    bins = pd.DataFrame(bins)
    ece = (bins["n"] / len(conf) * (bins["accuracy"] - bins["avg_confidence"]).abs()).sum()
    return bins, ece


def threshold_curve(conf, correct) -> pd.DataFrame:
    """For every cut-off: accept predictions with confidence >= cut-off,
    send the rest to the analyst."""
    rows = []
    for t in np.round(np.arange(0, 1.0001, 0.01), 2):
        accepted = conf >= t
        n = int(accepted.sum())
        rows.append({"threshold": t, "n_accepted": n,
                     "auto_accepted": n / len(conf),
                     "accuracy_of_accepted": correct[accepted].mean() if n else np.nan,
                     "to_analyst": 1 - n / len(conf)})
    return pd.DataFrame(rows)


def top_confident_classes(y_pred, conf, correct, min_predictions: int) -> pd.DataFrame:
    """Classes the model is most sure about when it predicts them.
    `gap` = confidence - accuracy: positive means overconfident."""
    g = pd.DataFrame({"class": y_pred, "conf": conf, "correct": correct}).groupby("class")
    t = pd.DataFrame({"predicted rows": g.size(),
                      "avg confidence": g["conf"].mean(),
                      "accuracy when predicted": g["correct"].mean()})
    t["gap"] = t["avg confidence"] - t["accuracy when predicted"]
    t = t[t["predicted rows"] >= min_predictions]
    return t.sort_values("avg confidence", ascending=False).head(10).reset_index()


# ============================================================================
# 3. Charts (plotly)
# ============================================================================

def fig_html(fig: go.Figure, height: int = 450) -> str:
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=60, r=20, t=50, b=50))
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False})


def confusion_figure(y_true, y_pred, labels) -> go.Figure:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, row_sums, out=np.zeros(cm.shape), where=row_sums > 0)
    fig = go.Figure(go.Heatmap(
        z=share, x=labels, y=labels, text=cm, texttemplate="%{text}",
        colorscale="Blues", zmin=0, zmax=1, colorbar=dict(title="share of row"),
        hovertemplate="true: %{y}<br>predicted: %{x}<br>%{text} rows"
                      " (%{z:.0%} of this true class)<extra></extra>"))
    fig.update_layout(title="Confusion matrix (numbers = rows, colour = share of the true class)",
                      xaxis_title="predicted", yaxis_title="true")
    fig.update_yaxes(autorange="reversed")
    return fig


def one_vs_rest(y_true, classes):
    """0/1 matrix: one column per class, 1 where the row truly has that class."""
    Y = label_binarize(y_true, classes=classes)
    if len(classes) == 2:          # label_binarize gives one column for 2 classes
        Y = np.hstack([1 - Y, Y])
    return Y


def roc_figure(Y, proba, classes) -> go.Figure:
    fig = go.Figure()
    grid = np.linspace(0, 1, 201)
    tprs, aucs = [], []
    class_traces = []
    for i, c in enumerate(classes):
        n_pos = int(Y[:, i].sum())
        if n_pos == 0 or n_pos == len(Y):   # ROC needs both positives and negatives
            continue
        fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i])
        a = auc(fpr, tpr)
        tprs.append(np.interp(grid, fpr, tpr))
        aucs.append(a)
        class_traces.append(go.Scatter(x=fpr, y=tpr, mode="lines", visible="legendonly",
                                       name=f"{c} (n={n_pos}, AUC={a:.2f})"))
    fpr, tpr, _ = roc_curve(Y.ravel(), proba.ravel())
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(width=3),
                             name=f"micro average (AUC={auc(fpr, tpr):.2f})"))
    if tprs:
        fig.add_trace(go.Scatter(x=grid, y=np.mean(tprs, axis=0), mode="lines",
                                 line=dict(width=3),
                                 name=f"macro average (AUC={np.mean(aucs):.2f})"))
    fig.add_traces(class_traces)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="random",
                             line=dict(dash="dash", color="grey")))
    fig.update_layout(title="ROC curves (click a class in the legend to show it)",
                      xaxis_title="false positive rate", yaxis_title="true positive rate")
    return fig


def pr_figure(Y, proba, classes) -> go.Figure:
    fig = go.Figure()
    aps, class_traces = [], []
    for i, c in enumerate(classes):
        n_pos = int(Y[:, i].sum())
        if n_pos == 0:
            continue
        precision, recall, _ = precision_recall_curve(Y[:, i], proba[:, i])
        ap = average_precision_score(Y[:, i], proba[:, i])
        aps.append(ap)
        class_traces.append(go.Scatter(x=recall, y=precision, mode="lines",
                                       visible="legendonly",
                                       name=f"{c} (n={n_pos}, AP={ap:.2f})"))
    precision, recall, _ = precision_recall_curve(Y.ravel(), proba.ravel())
    ap_micro = average_precision_score(Y.ravel(), proba.ravel())
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", line=dict(width=3),
                             name=f"micro average (AP={ap_micro:.2f})"))
    fig.add_traces(class_traces)
    macro = f", macro AP = {np.mean(aps):.2f}" if aps else ""
    fig.update_layout(title=f"Precision-recall curves{macro} (click a class to show it)",
                      xaxis_title="recall", yaxis_title="precision")
    return fig


def threshold_figure(curve: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, name in [("auto_accepted", "share auto-accepted"),
                      ("accuracy_of_accepted", "accuracy of accepted rows"),
                      ("to_analyst", "share sent to analyst")]:
        fig.add_trace(go.Scatter(x=curve["threshold"], y=curve[col], mode="lines", name=name,
                                 customdata=curve["n_accepted"],
                                 hovertemplate="cut-off %{x:.2f}: %{y:.1%}"
                                               " (%{customdata} rows accepted)"))
    fig.update_layout(title="Threshold analysis: accept predictions with confidence >= cut-off",
                      xaxis_title="confidence cut-off", yaxis_tickformat=".0%",
                      hovermode="x unified")
    return fig


def calibration_figure(bins: pd.DataFrame, ece: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                             line=dict(dash="dash", color="grey")))
    fig.add_trace(go.Scatter(x=bins["avg_confidence"], y=bins["accuracy"],
                             mode="lines+markers", name="model", marker=dict(size=10),
                             customdata=bins[["n", "bin"]],
                             hovertemplate="confidence %{customdata[1]}: %{customdata[0]} rows"
                                           "<br>avg confidence %{x:.2f}, right %{y:.0%}"
                                           "<extra></extra>"))
    fig.update_layout(title=f"Calibration (ECE = {ece:.3f}; below the line = overconfident)",
                      xaxis_title="average confidence", yaxis_title="share correct",
                      xaxis_range=[0, 1], yaxis_range=[0, 1.02])
    return fig


def confidence_hist_figure(conf, correct) -> go.Figure:
    fig = go.Figure()
    for mask, name in [(correct, "correct"), (~correct, "wrong")]:
        fig.add_trace(go.Histogram(x=conf[mask], name=name, opacity=0.6,
                                   xbins=dict(start=0, end=1, size=0.05)))
    fig.update_layout(title="Confidence of correct vs wrong predictions", barmode="overlay",
                      xaxis_title="confidence", yaxis_title="rows")
    return fig


# ============================================================================
# 4. HTML
# ============================================================================

CSS = """
body { font-family: Segoe UI, Arial, sans-serif; margin: 0; color: #222; background: #f6f7f9; }
header { background: #1f3b57; color: white; padding: 16px 32px; }
header h1 { margin: 0 0 4px 0; font-size: 22px; }
nav { background: white; padding: 8px 32px; border-bottom: 1px solid #ddd;
      position: sticky; top: 0; z-index: 10; }
nav a { margin-right: 16px; color: #1f3b57; text-decoration: none; font-size: 14px; }
main { padding: 16px 32px; }
section { background: white; border: 1px solid #e2e4e8; border-radius: 6px;
          padding: 16px 20px; margin-bottom: 20px; }
h2 { margin-top: 0; font-size: 18px; }
.note { color: #666; font-size: 13px; }
.cards { display: flex; flex-wrap: wrap; gap: 12px; }
.card { border: 1px solid #e2e4e8; border-radius: 6px; padding: 10px 14px; min-width: 130px; }
.card .v { font-size: 22px; font-weight: 600; }
.card .k { font-size: 12px; color: #666; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
table.tbl { border-collapse: collapse; font-size: 13px; }
table.tbl th, table.tbl td { border-bottom: 1px solid #e2e4e8; padding: 4px 10px; text-align: left; }
table.tbl th { background: #f0f2f5; }
.scroll { overflow: auto; max-height: 600px; }
#explorer th { cursor: pointer; position: sticky; top: 0; white-space: nowrap; }
#explorer td { white-space: nowrap; }
#explorer tr.wrong td { background: #fdecec; }
.filters { margin-bottom: 10px; font-size: 14px; }
.filters label { margin-right: 16px; }
.best { font-weight: 700; color: #0b6e2e; }
/* dark mode: invert the page, invert the charts back so they keep their colours */
html.dark { filter: invert(1) hue-rotate(180deg); background: #111; }
html.dark .js-plotly-plot { filter: invert(1) hue-rotate(180deg); }
#dark-btn { float: right; font-size: 18px; cursor: pointer; background: none; border: none; }
"""


def table_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, classes="tbl", border=0,
                      float_format=lambda x: f"{x:.3f}", na_rep="-")


def page(title: str, subtitle: str, nav: list, body: str, plotly: bool) -> str:
    links = "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in nav)
    js = f"<script>{get_plotlyjs()}</script>" if plotly else ""
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{CSS}</style>{js}</head>
<body><header><button id="dark-btn" title="dark mode"
  onclick="document.documentElement.classList.toggle('dark')">🌙</button>
<script>if (matchMedia("(prefers-color-scheme: dark)").matches)
  document.documentElement.classList.add("dark");</script>
<h1>{html.escape(title)}</h1><div>{html.escape(subtitle)}</div></header>
<nav>{links}</nav><main>{body}</main></body></html>"""


def explorer_html(table: pd.DataFrame) -> str:
    """Every test row in a sortable, filterable table (plain JavaScript)."""
    data = table.to_json(orient="split", index=False).replace("</", "<\\/")
    return """
<div class="filters">
  <label><input type="checkbox" id="f-wrong"> only wrong predictions</label>
  <label>class (true or predicted) <select id="f-class"><option value="">all</option></select></label>
  <label>confidence from <input type="number" id="f-min" value="0" min="0" max="1" step="0.05" style="width:60px"></label>
  <label>to <input type="number" id="f-max" value="1" min="0" max="1" step="0.05" style="width:60px"></label>
  <span id="f-count" class="note"></span>
</div>
<p class="note">Click a column header to sort. Red rows are wrong predictions.</p>
<div class="scroll"><table class="tbl" id="explorer"><thead></thead><tbody></tbody></table></div>
<script>
(function () {
  const DATA = """ + data + """;
  const cols = DATA.columns, rows = DATA.data;
  const iTrue = cols.indexOf("true_label"), iPred = cols.indexOf("predicted");
  const iConf = cols.indexOf("confidence"), iOk = cols.indexOf("correct");
  let sortCol = iConf, sortAsc = true;   // start with the least confident rows

  const esc = v => v === null ? "" : String(v).replace(/[&<>"]/g,
      c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const select = document.getElementById("f-class");
  [...new Set(rows.flatMap(r => [r[iTrue], r[iPred]]))].sort().forEach(c => {
    const o = document.createElement("option"); o.value = c; o.textContent = c; select.appendChild(o);
  });

  function render() {
    const onlyWrong = document.getElementById("f-wrong").checked;
    const cls = select.value;
    const lo = parseFloat(document.getElementById("f-min").value) || 0;
    const hiRaw = parseFloat(document.getElementById("f-max").value);
    const hi = isNaN(hiRaw) ? 1 : hiRaw;
    const shown = rows.filter(r => (!onlyWrong || !r[iOk])
        && (!cls || r[iTrue] === cls || r[iPred] === cls)
        && r[iConf] >= lo && r[iConf] <= hi);
    shown.sort((a, b) => {
      const x = a[sortCol], y = b[sortCol];
      if (x === y) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      return (x < y ? -1 : 1) * (sortAsc ? 1 : -1);
    });
    document.querySelector("#explorer thead").innerHTML = "<tr>" + cols.map((c, i) =>
        `<th data-i="${i}">${esc(c)}${i === sortCol ? (sortAsc ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>";
    document.querySelector("#explorer tbody").innerHTML = shown.map(r =>
        `<tr class="${r[iOk] ? "" : "wrong"}">` + r.map(v => `<td>${esc(v)}</td>`).join("") + "</tr>").join("");
    document.getElementById("f-count").textContent = `${shown.length} of ${rows.length} rows`;
    document.querySelectorAll("#explorer th").forEach(th => th.onclick = () => {
      const i = +th.dataset.i;
      sortAsc = i === sortCol ? !sortAsc : true;
      sortCol = i;
      render();
    });
  }
  ["f-wrong", "f-class", "f-min", "f-max"].forEach(id =>
      document.getElementById(id).addEventListener("input", render));
  render();
})();
</script>"""


def cards_html(m: dict) -> str:
    items = [("test rows", f"{m['n_test']}"), ("accuracy", f"{m['accuracy']:.3f}"),
             ("balanced accuracy", f"{m['balanced_accuracy']:.3f}"),
             ("precision macro", f"{m['precision_macro']:.3f}"),
             ("recall macro", f"{m['recall_macro']:.3f}"), ("F1 macro", f"{m['f1_macro']:.3f}"),
             ("precision weighted", f"{m['precision_weighted']:.3f}"),
             ("recall weighted", f"{m['recall_weighted']:.3f}"),
             ("F1 weighted", f"{m['f1_weighted']:.3f}"),
             ("avg confidence", f"{m['avg_confidence']:.3f}"), ("ECE", f"{m['ece']:.3f}")]
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="v">{v}</div><div class="k">{k}</div></div>'
        for k, v in items) + "</div>"


# ============================================================================
# 5. One report per model
# ============================================================================

def evaluate_model(model, name: str, rows, X_test, y_test, cfg: dict,
                   subtitle: str, min_predictions: int):
    d = cfg["data"]
    features = list(getattr(model, "feature_names_in_", X_test.columns))
    proba = model.predict_proba(X_test[features])
    classes = np.asarray(model.classes_)
    # Prediction = the most probable class, so `confidence` always belongs to it.
    y_pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    y_true = y_test.to_numpy()
    correct = y_true == y_pred
    labels = sorted(set(y_true) | set(y_pred))

    metrics = overall_metrics(y_true, y_pred, conf)
    Y = one_vs_rest(y_true, classes)
    bins, ece = calibration_bins(conf, correct)
    curve = threshold_curve(conf, correct)
    top10 = top_confident_classes(y_pred, conf, correct, min_predictions)

    # explorer table: info columns, prediction columns, then the model's features
    top3 = [", ".join(f"{classes[j]} ({proba[i, j]:.2f})" for j in row)
            for i, row in enumerate(np.argsort(-proba, axis=1)[:, :3])]
    info_cols = [c for c in [d["date_column"], *d["drop_columns"]] if c in rows.columns]
    info = rows[info_cols].copy()
    if d["date_column"] in info:
        info[d["date_column"]] = info[d["date_column"]].dt.strftime("%Y-%m-%d")
    preds = pd.DataFrame({"true_label": y_true, "predicted": y_pred,
                          "confidence": conf.round(3), "correct": correct,
                          "top_3": top3}, index=rows.index)
    feats = X_test[[c for c in features if c not in info_cols]].round(3)
    explorer = pd.concat([info, preds, feats], axis=1)

    thr_table = curve[curve["threshold"].isin(THRESHOLD_TABLE)].copy()
    n_classes = len(labels)
    body = f"""
<section id="overview"><h2>Overall metrics (test set)</h2>{cards_html(metrics)}
<p class="note">Macro = every class counts equally (rare classes matter).
Weighted = classes count by their size (dominated by common classes).
ECE = calibration error, 0 is perfect.</p></section>

<section id="perclass"><h2>Per-class metrics</h2>
<p class="note">Sorted by number of true rows. Classes with few rows have unreliable scores.</p>
{table_html(per_class_table(y_true, y_pred, labels))}</section>

<section id="confusion"><h2>Confusion matrix</h2>
{fig_html(confusion_figure(y_true, y_pred, labels), height=max(450, 35 * n_classes + 200))}</section>

<section id="curves"><h2>ROC and precision-recall curves</h2>
<p class="note">One-vs-rest: each class against all others. With skewed classes,
precision-recall is more honest than ROC.</p>
<div class="grid2"><div>{fig_html(roc_figure(Y, proba, classes), 500)}</div>
<div>{fig_html(pr_figure(Y, proba, classes), 500)}</div></div></section>

<section id="threshold"><h2>Threshold analysis</h2>
<p class="note">If predictions above the cut-off are accepted automatically and the rest
go to the analyst: how many are accepted, and how often are the accepted ones right?</p>
{fig_html(threshold_figure(curve))}{table_html(thr_table)}</section>

<section id="confidence"><h2>Confidence analysis</h2>
<p class="note">Average confidence: {conf.mean():.3f} overall,
{conf[correct].mean() if correct.any() else float("nan"):.3f} when correct,
{conf[~correct].mean() if (~correct).any() else float("nan"):.3f} when wrong.</p>
<h3>Top 10 most confidently predicted classes (at least {min_predictions} predictions)</h3>
<p class="note">gap = confidence - accuracy. A large positive gap = overconfident class.</p>
{table_html(top10) if len(top10) else '<p class="note">No class has enough predictions.</p>'}
<div class="grid2"><div>{fig_html(calibration_figure(bins, ece))}</div>
<div>{fig_html(confidence_hist_figure(conf, correct))}</div></div>
<p class="note">Calibration: predictions are grouped by confidence. If the model says 0.8,
it should be right about 80% of the time. Below the dashed line = overconfident.</p>
{table_html(bins)}</section>

<section id="explorer-sec"><h2>Prediction explorer</h2>{explorer_html(explorer)}</section>
"""
    nav = [("overview", "Overview"), ("perclass", "Per class"), ("confusion", "Confusion"),
           ("curves", "ROC / PR"), ("threshold", "Thresholds"),
           ("confidence", "Confidence"), ("explorer-sec", "Explorer")]
    report = page(f"{name} - {d['target']}", subtitle, nav, body, plotly=True)
    return report, metrics


def index_html(summary: pd.DataFrame, title: str, subtitle: str) -> str:
    """All models side by side. Best value per column in green (lowest for ECE)."""
    cols = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted", "avg_confidence", "ece"]
    best = {c: (summary[c].min() if c == "ece" else summary[c].max())
            for c in cols if c != "avg_confidence"}
    head = "<tr><th>model</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
    body_rows = []
    for _, r in summary.iterrows():
        cells = "".join(
            f'<td class="{"best" if c in best and np.isclose(r[c], best[c]) else ""}">{r[c]:.3f}</td>'
            for c in cols)
        name = html.escape(r["model"])
        body_rows.append(f'<tr><td><a href="{name}.html">{name}</a></td>{cells}</tr>')
    body = f"""<section id="compare"><h2>Model comparison (test set)</h2>
<p class="note">Sorted by F1 macro. Click a model for its full report.</p>
<table class="tbl">{head}{"".join(body_rows)}</table></section>"""
    return page(title, subtitle, [("compare", "Comparison")], body, plotly=False)


def run(model_path, config_path=None, features_path=None, min_predictions=5,
        open_browser=True):
    model_path = Path(model_path)
    if model_path.is_dir():
        run_dir, model_files = model_path, sorted(model_path.glob("*.joblib"))
    else:
        run_dir, model_files = model_path.parent, [model_path]
    if not model_files:
        raise FileNotFoundError(f"No .joblib files in {model_path}")

    # Config: given path > copy in the run folder > project config.yaml
    if config_path is None:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            config_path = Path("config.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    features_path = features_path or cfg["data"]["features_path"]

    rows, X_test, y_test = load_test_set(cfg, features_path)
    date_col = cfg["data"]["date_column"]
    subtitle = (f"run: {run_dir.name} | test set: {len(X_test)} rows, "
                f"{rows[date_col].min():%Y-%m-%d} to {rows[date_col].max():%Y-%m-%d} | "
                f"config: {config_path}")
    print(f"config: {config_path}\nfeatures: {features_path}\n{len(X_test)} test rows\n")

    out_dir = run_dir / "evaluator"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for file in model_files:
        model = joblib.load(file)
        if not hasattr(model, "predict_proba"):    # safety net: report needs confidence
            print(f"skipped {file.stem}: no predict_proba (wrap it in CalibratedClassifierCV)")
            continue
        report, metrics = evaluate_model(model, file.stem, rows, X_test, y_test, cfg,
                                         subtitle, min_predictions)
        (out_dir / f"{file.stem}.html").write_text(report, encoding="utf-8")
        summary.append({"model": file.stem, **metrics})
        print(f"{file.stem:<25} f1_macro {metrics['f1_macro']:.3f}   "
              f"accuracy {metrics['accuracy']:.3f}   -> {out_dir / (file.stem + '.html')}")

    if not summary:
        print("No model could be evaluated.")
        return
    summary = pd.DataFrame(summary).sort_values("f1_macro", ascending=False)
    index = out_dir / "index.html"
    index.write_text(index_html(summary, f"Model comparison - {cfg['data']['target']}", subtitle),
                     encoding="utf-8")
    print(f"\ncomparison -> {index}")
    if open_browser:
        webbrowser.open(index.resolve().as_uri())


if __name__ == "__main__":
    run(MODEL_PATH, CONFIG_PATH, FEATURES_PATH, MIN_PREDICTIONS, OPEN_BROWSER)
