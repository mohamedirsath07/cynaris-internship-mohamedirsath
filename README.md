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
```

Key Python files:

- `app.py` — Flask web-app entry point for the local project homepage.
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

## Day 1 screenshot

![Week 1 Foundation app running](./assets/week1-foundation.png)

## Notes

The three specialist roles are deterministic local Python stages, not external LLM agents. This keeps the analysis reproducible and does not require API credentials.
