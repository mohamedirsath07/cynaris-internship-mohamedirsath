from pathlib import Path

from flask import Flask
from flask import render_template_string

from ai_ml.data_loader import load_dataset

app = Flask(__name__)
DATASET_PATH = Path(__file__).resolve().parent / "data" / "sample_dataset.csv"

HOME_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Week 1 Bike Share Dataset</title>
  <style>
    body { font: 16px/1.5 Arial, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #172033; }
    .summary { background: #edf8f1; border-left: 4px solid #16834a; padding: 1rem; }
    .table-wrapper { overflow-x: auto; }
    table { border-collapse: collapse; font-size: .85rem; width: 100%; }
    th, td { border: 1px solid #d5dce5; padding: .45rem; text-align: right; white-space: nowrap; }
    th { background: #f0f4f8; }
    th:nth-child(2), td:nth-child(2) { text-align: left; }
  </style>
</head>
<body>
  <h1>Week 1 Foundation: Bike Share Dataset</h1>
  <section class="summary">
    <strong>Dataset loaded successfully.</strong>
    <p>{{ row_count }} rows and {{ column_count }} columns from
       <code>data/sample_dataset.csv</code>.</p>
  </section>
  <h2>First five rows</h2>
  <div class="table-wrapper">
    <table>
      <thead><tr>{% for column in columns %}<th>{{ column }}</th>{% endfor %}</tr></thead>
      <tbody>
      {% for row in rows %}
        <tr>{% for column in columns %}<td>{{ row[column] }}</td>{% endfor %}</tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
</body>
</html>
"""

@app.get("/")
def home():
    dataset = load_dataset(DATASET_PATH)
    return render_template_string(
        HOME_PAGE,
        row_count=len(dataset),
        column_count=len(dataset.columns),
        columns=dataset.columns,
        rows=dataset.head().to_dict(orient="records"),
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
