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

## Day 1 screenshot

![Week 1 Foundation app running](./assets/week1-foundation.png)

## Notes

The three specialist roles are deterministic local Python stages, not external LLM agents. This keeps the analysis reproducible and does not require API credentials.
