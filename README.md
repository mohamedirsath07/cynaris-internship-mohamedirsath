# Week 1 Foundation: Bike Share Analysis

This project analyzes daily bike-share demand with a small, local researcher → writer → reviewer workflow.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate the environment:
   ```bash
   .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
4. Run the web application:
   ```bash
   python app.py
   ```
5. Open the app in the browser at:
   ```text
   http://127.0.0.1:5000
   ```

6. Run the data analysis after the sample CSV is available:
   ```bash
   python run_analysis.py
   ```

## Day 2: Codebase structure

Folder structure (the local `.venv/` and Git `.git/` metadata are not committed):

```text
ai_ml/                     CSV loading, statistics, charts, and specialist stages
assets/                    Screenshot from the Day 1 local app setup
data/                      Committed input dataset used by the analysis
docs/                      Loaded-data screenshot and generated analysis chart
```

Key Python files:

- `app.py` — Flask web-app entry point; displays dataset dimensions and a five-row preview.
- `run_analysis.py` — command-line entry point for loading, analyzing, and reporting on the CSV.
- `ai_ml/data_loader.py` — reads CSV data and prints dimensions, data types, and a five-row preview.
- `ai_ml/analysis.py` — validates analysis columns, computes demand statistics, and creates the visualization.
- `ai_ml/specialists.py` — runs researcher, writer, and reviewer roles in sequence.

Configuration: no `.env`, `config.py`, or `settings.py` is used. The analysis input and output paths are configurable with `--data` and `--output`; their defaults are set in `run_analysis.py`. The Flask host and port are set in `app.py`.

## Day 3: Data flow and role hand-offs

```text
CSV -> pandas loader -> dataset -> researcher -> writer -> reviewer -> stdout report
                           \-> Matplotlib/Seaborn -> docs/week1_output.png
```

- **Input:** UCI daily bike-share records, including date, season, normalized temperature, and rental count.
- **Processing:** `data_loader.py` reads and previews the CSV; `analysis.py` validates fields and computes demand summaries.
- **Output:** the reviewed report is printed to stdout; the chart is written to `docs/week1_output.png`.
- **Researcher:** goal is to gather evidence; task is to calculate average/median demand, strongest-demand season, and temperature-demand correlation.
- **Writer:** goal is to make the findings useful to operations staff; task is to turn the measurements into a concise summary.
- **Reviewer:** goal is to keep the result evidence-based; task is to check the draft and add a caveat against interpreting correlation as causation.

The hand-off is sequential: the researcher passes measured findings to the writer, then the writer's draft and the same findings go to the reviewer. These are explicit local Python functions, not autonomous LLM agents; delegation is represented by passing each stage's output to the next without claiming an external model call.

## Day 4: Load sample data

Business question: how do season and normalized temperature relate to daily bike rentals, and what descriptive patterns could help a bike-share operations team plan capacity? The researcher quantifies those patterns, the writer summarizes them, and the reviewer checks that the report does not imply causation.

The project loads the daily `day.csv` from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), licensed CC BY 4.0. The committed copy is `data/sample_dataset.csv`; pandas reports 731 rows, 16 columns, column data types, and the first five rows.

![Browser preview showing the loaded dataset](./docs/day4_dataset_preview.png)

## Day 5: First output

This project summarizes daily bike-share demand with a reproducible three-stage researcher, writer, and reviewer workflow. It analyzes the public UCI Bike Sharing daily dataset (731 records from 2011–2012) using season and normalized temperature as descriptive features. The reviewed report is printed to stdout, and the Seaborn/Matplotlib chart is saved to `docs/week1_output.png`.

Review notes: the run found the highest average demand in summer and a positive temperature-demand correlation of 0.63. These are descriptive associations, not causal findings.

![Bike rental demand analysis](./docs/week1_output.png)

## Day 1 screenshot

![Week 1 Foundation app running](./assets/week1-foundation.png)

## Notes

The three specialist roles are deterministic local Python stages, not external LLM agents. This keeps the analysis reproducible and does not require API credentials.
