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

6. Run the data analysis:
   ```bash
   python run_analysis.py
   ```
7. Run the Week 2 preprocessing pipeline:
   ```bash
   python preprocessing/pipeline.py
   ```

## Day 2: Codebase structure

Folder structure (the local `.venv/` and Git `.git/` metadata are not committed):

```text
ai_ml/                     CSV loading, statistics, charts, and specialist stages
assets/                    Screenshot from the Day 1 local app setup
data/                      Committed input dataset used by the analysis
docs/                      Loaded-data screenshot and generated analysis chart
notebooks/                 Executed Week 2 exploration, feature, and scaling notebooks
preprocessing/             Reusable missing-value, feature, and model-preparation code
models/                    Fitted training-only preprocessing artifact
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

## Week 1 milestone: Research and architecture design

### Literature review

1. **Kim, Park, Shin, and Oh (2022), “Prediction of Bike Share Demand by Machine Learning: Role of Vehicle Accident as the New Feature.”** The authors compare Random Forest, XGBoost, and LightGBM and report that adding local traffic-accident counts improves their RMSLE results. This supports testing tree ensembles and considering external signals, but the committed daily dataset does not contain accident counts, so this project will not claim to reproduce that feature or result. [Article and abstract](https://www.igi-global.com/article/prediction-of-bike-share-demand-by-machine-learning/288513) · [DOI](https://doi.org/10.4018/IJBAN.288513)
2. **Cortez-Ordoñez, Vázquez, and Sanchez-Espigares (2023), “Scalability evaluation of forecasting methods applied to bicycle sharing systems.”** Across systems of different sizes, the study reports that model performance depends on system scale; Random Forest is strongest for the Barcelona system, while Prophet performs better for the small and large systems. This argues for a simple benchmark and time-aware evaluation rather than assuming one model generalizes to every sharing system. [Open article record](https://pubmed.ncbi.nlm.nih.gov/37810852/) · [DOI](https://doi.org/10.1016/j.heliyon.2023.e20129)
3. **Wang (2026), “A Comparative Study of Machine Learning Models for Bike Sharing Demand Prediction: A Feature-Centric Approach.”** The study compares Linear Regression, Decision Tree, and Random Forest on hourly time and weather features, reporting the Random Forest as best among those models using RMSE, MAE, and R². Its hourly Kaggle data and reported metrics differ from this project's daily UCI data, so its score is not treated as an expected result here. [Article and abstract](https://drpress.org/ojs/index.php/fcis/article/view/35806) · [DOI](https://doi.org/10.54097/j0anz382)

**Design takeaway:** begin with an interpretable linear baseline and a Random Forest candidate, use only features available in the daily dataset, and compare them on chronological holdouts. The UCI description identifies `cnt` as total rentals and `casual`/`registered` as component counts; therefore those component columns must be excluded from predictors to prevent target leakage. [UCI dataset description](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

### Proposed supervised-model architecture

```text
data/sample_dataset.csv
  -> validate schema and parse dteday
  -> derive calendar features; exclude instant, casual, registered, and cnt from X
  -> chronological train/validation/test split
  -> preprocessing: one-hot encode categorical fields; pass numeric weather fields through
  -> baseline: training-set median predictor
  -> candidate: RandomForestRegressor
  -> evaluate on the untouched latest-date test set; report metrics and residual checks
```

- **Task:** daily count regression; target `cnt` (non-negative integer rental count).
- **Candidate inputs:** season, year, month, weekday, holiday, working-day and weather categories; normalized temperature, feels-like temperature, humidity, and wind speed; calendar features derived from `dteday`.
- **Preprocessing:** keep date order; one-hot encode categorical features with unknown-category handling; pass numeric features to the tree model without scaling. Fit all preprocessing on training data only.
- **Models:** compare a training-median `DummyRegressor` baseline with a `RandomForestRegressor`. Select/tune settings only within the training period using forward-chaining `TimeSeriesSplit`; do not shuffle rows.
- **Leakage exclusions:** drop the row index `instant`, the target `cnt` from inputs, and `casual` and `registered` because they sum to the target.

### Evaluation plan

Reserve the latest 20% of dates as a final chronological test set; use earlier dates for training and forward-chaining validation. Report **MAE** (average absolute rental-count error), **RMSE** (penalizes larger misses), **RMSLE** (relative error for non-negative counts), and **R²** (variance explained). Compare each model against the training-median baseline; select a candidate by lower validation MAE, then report all metrics on the untouched test period. No predictive-model test scores are claimed yet: the existing Day 5 result is descriptive analysis, not a trained forecasting model.

## Day 5: First output

This project summarizes daily bike-share demand with a reproducible three-stage researcher, writer, and reviewer workflow. It analyzes the public UCI Bike Sharing daily dataset (731 records from 2011–2012) using season and normalized temperature as descriptive features. The reviewed report is printed to stdout, and the Seaborn/Matplotlib chart is saved to `docs/week1_output.png`.

Review notes: the run found the highest average demand in summer and a positive temperature-demand correlation of 0.63. These are descriptive associations, not causal findings.

![Bike rental demand analysis](./docs/week1_output.png)

## Week 1 Day 1: NumPy fundamentals

The executed [NumPy fundamentals notebook](./notebooks/week1_day1_numpy.ipynb) creates 1D, 2D, and 3D arrays; demonstrates broadcasting, vectorized arithmetic, and matrix multiplication; and uses NumPy to calculate statistics from `data/sample_dataset.csv`. On this 731-row dataset, mean daily rentals are 4,504.35, population standard deviation is 1,935.89, and temperature/rentals correlation is 0.6275. The correlation is descriptive, not causal.

## Week 1 Day 2: Pandas for data manipulation

The executed [Pandas lesson notebook](./notebooks/week1_day2_pandas.ipynb) loads the 36 Indian states and union territories from `data/india-states.csv`, inspects the data, and demonstrates filtering, `groupby`, `merge`, and `pivot_table`. It exports the cleaned dataset to `data/exports/india_states_cleaned.csv` and `data/exports/india_states_cleaned.parquet`. For this small table, the CSV is 6,377 bytes and Parquet is 18,004 bytes; Parquet metadata overhead makes it larger at this scale.

The state dataset is attributed to [GlobeMetrics](https://globemetrics.org/downloads/india-states.csv) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its source notes cite Census of India 2011 (ORGI) and RGI Technical Group projections. Census counts and 2026 projections are kept in separate columns, and the notebook's region labels are for teaching purposes.

## Week 1 Day 3: Data loading, cleaning and inspection

The executed [loading and cleaning notebook](./notebooks/week1_day3_loading_cleaning.ipynb) loads `data/sample_dataset.csv` with pandas, inspects the 731-row, 16-column structure and dtypes, runs the reusable cleaning helper, and verifies `data/cleaned_dataset.csv`. The source and cleaned datasets contain zero missing values, so the source case preserves all rows and columns. Synthetic records verify numeric median imputation, categorical mode imputation, and dropping a column above the 40% missing-value threshold.

Run `python preprocessing/cleaning.py` to recreate the cleaned CSV. Run `python -m unittest discover -s tests -v` to execute the four focused cleaning tests. The helper rejects empty data and preserves an assertion that cleaning leaves no missing values.

## Week 1 Day 4: Exploratory Data Analysis

The executed [EDA notebook](./notebooks/week1_day4_eda.ipynb) inspects the bike-share schema with `DataFrame.info()`, reports descriptive statistics and null counts, checks duplicate records and date coverage, and summarizes numeric rentals and categorical month/weather frequencies. Its saved plots show the `cnt` distribution and the ten most frequent month categories. The 731-row source has no missing or duplicate records; `casual` and `registered` sum to `cnt` on every row, so they must be excluded from model predictors to prevent target leakage.

The notebook's approximately 200-word narrative discusses the two-year coverage limit, categorical numeric codes, chronological evaluation, and recommended preprocessing. Run all notebook cells from either the repository root or `notebooks/`; the distribution chart is saved to `docs/week1_day4_eda_distributions.png`.

## Week 2 Day 1: EDA

The executed notebook [week2_day1_eda.ipynb](./notebooks/week2_day1_eda.ipynb) summarizes `cnt`, plots and saves its distribution, reports the three strongest numeric correlations with the target while excluding target components, and lists columns exceeding 5% missing values. On this dataset, `cnt` ranges from 22 to 8,714 (mean 4,504); there are no columns above the missingness threshold. The histogram shows substantial daily variation, so later model evaluation will use chronological splits rather than assuming a normal target distribution.

![Daily rental count distribution](./docs/week2_target_distribution.png)

## Week 2 Day 2: Missing-data handling

The source dataset has **zero missing values**, so the committed `data/cleaned_dataset.csv` keeps all 731 rows and 16 original columns unchanged. `preprocessing/cleaning.py` applies median imputation to numeric columns, mode imputation (or `Unknown` if no mode exists) to categorical columns, drops columns with more than 40% missing values, and asserts that no missing values remain. Its strategy is also tested with synthetic missing values so the no-missing source case does not bypass coverage of the imputation rules.

## Week 2 Day 3: Handling imbalanced data with SMOTE

Run `python models/train_smote.py` or open the executed [SMOTE notebook](./notebooks/week2_day3_smote_imbalanced_data.ipynb) to compare the untreated logistic baseline with logistic regression trained after training-only SMOTE. The chronological training split has 292 low-demand and 292 high-demand records, so SMOTE leaves it unchanged. On the untouched 147-row holdout, baseline and SMOTE both reach **0.884 accuracy** and **0.931 F1**, showing that SMOTE is not guaranteed to improve performance. SMOTE predictions are saved to `models/smote_predictions.csv`, and the model name/metrics are recorded in `models/results.csv`.

The synthetic example deliberately starts with four low-demand and five high-demand rows, demonstrating that SMOTE creates synthetic minority observations and balances the training classes. The tests in `tests/test_smote.py` verify class balancing and preserve holdout independence.

## Week 2 Day 3: Feature engineering

The executed [feature engineering notebook](./notebooks/feature_engineering.ipynb) adds calendar year/month/day-of-week/day-of-year, a weekend indicator, a temperature × humidity interaction, and cool/mild/warm/hot temperature bands. The calendar fields express recurring timing patterns, while the interaction and bins test plausible non-linear weather relationships. All 731 rows remain, and the engineered table has 23 columns with zero missing values. EDA is rerun in the notebook; descriptive correlations alone do not establish predictive value.

## Week 2 Day 4: Scaling

The executed [scaling notebook](./notebooks/scaling.ipynb) sorts by date, reserves the latest 20% (147 records) as holdout, and fits `StandardScaler` plus `OneHotEncoder` on the earliest 584 training rows only. It compares the temperature distribution before and after scaling and saves the fitted preprocessing transformer to `models/scaler.pkl` for reuse. Fitting only on training dates prevents holdout-distribution leakage; scaling is useful for gradient/distance-based models, though tree models typically do not require it.

![Training temperature before and after scaling](./docs/week2_scaling_comparison.png)

## Week 2 Day 1: Feature engineering and encoding

The executed [feature encoding and scaling notebook](./notebooks/week2_day1_feature_encoding_scaling.ipynb) builds a reproducible synthetic student exam dataset, uses `OneHotEncoder` for nominal inputs, `OrdinalEncoder` for ordered experience levels, and `LabelEncoder` for grade targets. It compares `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on training data with an intentional study-hours outlier; the plot is saved to `docs/week2_day1_scaling_comparison.png`. `SelectKBest` with ANOVA F-scores selects the top five encoded features using the training split only. The output is a small synthetic exercise and feature scores are not real-world or causal findings.

## Week 2 Day 5: End-to-end preprocessing pipeline

Run `python preprocessing/pipeline.py` to load `data/cleaned_dataset.csv`, recheck missing values, derive calendar and weather features, exclude `instant`/`casual`/`registered`/`cnt` from predictor inputs, and split chronologically (80% earliest dates for training, latest 20% for holdout). The callable `preprocess(df)` returns transformed `X` and target `y`; passing a fitted transformer reuses training-only preprocessing on later data. The command reports **584 training and 147 holdout rows** and saves the fitted preprocessing transformer to `models/scaler.pkl`. It completes without errors.

The saved artifact contains a `ColumnTransformer` with `StandardScaler` for numeric fields and one-hot encoding for categorical fields. No predictive estimator is trained by this preprocessing task; the output is ready to feed into a later modeling step.

The [Titanic end-to-end notebook](./notebooks/week2_day5_titanic_pipeline.ipynb) applies the same train-only preprocessing principles to Seaborn's [Titanic example data](https://github.com/mwaskom/seaborn-data). It summarizes missingness and survival groups, engineers family and passenger-group features, imputes numeric and categorical values, one-hot encodes categories, scales numeric inputs, and exports separate train/test features, labels, and a complete fitted feature-engineering/preprocessing pipeline. The passenger group comes from Seaborn's `who` field or a name-derived title when names are available. `alive`, `boat`, and `body` are excluded to prevent target and post-outcome leakage. The saved pipeline can transform new unlabeled raw passenger rows. The raw dataset is fetched when the notebook runs and is not committed; network access is needed on the first run.

Run `python preprocessing/titanic_pipeline.py` to fetch the example data and create `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`, and `titanic_preprocessor.joblib` under the ignored `data/processed/titanic/` directory. Pass `--input <path-to-csv>` to use a local Titanic CSV instead. The EDA chart is saved to `docs/week2_day5_titanic_pipeline_eda.png`.

![Titanic source missingness and survival overview](./docs/week2_day5_titanic_pipeline_eda.png)

## Week 3 Day 1: Baseline classifier

Run `python models/train_baseline.py` to prepare a chronological 80/20 split using the shared Week 2 preprocessing. Because the Week 3 comparison tasks include classifiers, the target is **high demand** (`cnt` at or above the training-period median of 4,200 rentals/day); the threshold is derived from training rows only. A `LogisticRegression` baseline reaches **0.884 accuracy** and **0.931 F1** on the latest 147 holdout days. Holdout records are saved to `models/linear_predictions.csv`, and both metrics are appended to `models/results.csv`. No holdout records or target-component fields are used as predictors.

Run `python models/train_baseline.py` for the complete Week 3 Day 2 logistic-regression lesson. The [logistic-regression notebook](./notebooks/week3_day2_logistic_regression.ipynb) contains the core binary-classification workflow and classification report. The script also identifies the largest absolute coefficients and reports ROC-AUC for the chronological holdout. The visualization artifacts are `docs/week3_day2_logistic_confusion_matrix.png` and `docs/week3_day2_logistic_roc_curve.png`. Logistic regression uses the sigmoid function for binary decisions and softmax for multinomial class probabilities.

## Week 3 Linear Regression: Scikit-Learn

Run `python models/train_linear_regression.py` to fit ordinary least-squares Linear Regression, Ridge, and Lasso on the 584-row chronological training split and evaluate predictions on the latest 147 holdout days. The executed [linear-regression notebook](./notebooks/week3_day1_linear_regression.ipynb) reports holdout MAE, MSE, RMSE, R², and residual plots. Plain Linear Regression reached **745.178 MAE**, **1,107,528.088 MSE**, **1,052.392 RMSE**, and **0.685 R²**; Ridge and Lasso were close but did not clearly improve the holdout score. Predictions are saved to `models/linear_regression_predictions.csv`, and the fitted plain model with its preprocessor is saved to `models/linear_regression_model.pkl`.

![Linear regression residuals](./docs/week3_day1_linear_regression_residuals.png)

## Week 3 Day 2: Tree-based scoring

Run `python models/train_random_forest.py` to train a `RandomForestClassifier` on the same features, train-only 4,200-rental threshold, and chronological holdout. The forest scores **0.769 accuracy** and **0.845 F1**, below the logistic baseline on this time-based split, so it is recorded as a comparison rather than described as an improvement. Its 147 holdout scores are stored in `data/scored_records.csv`; metrics are appended to `models/results.csv`. The script reports its top five transformed-feature importances and saves the fitted estimator in `models/random_forest_classifier.pkl`.

The accompanying [tree-based classifier notebook](./notebooks/week3_day2_decision_tree_random_forest.ipynb) demonstrates overfitting risk, pruning through `max_depth`, and impurity-based feature importance. Ensemble bagging gives Random Forests many diverse trees with different bootstrap samples and feature choices.

## Week 3 Day 3: Interpretable tree rules

Run `python models/train_decision_tree.py` to fit a `DecisionTreeClassifier(max_depth=5)` on the same train-only threshold and chronological holdout. The tree achieves **0.721 accuracy** and **0.808 F1**, and its comparable metrics are appended to `models/results.csv`. Human-readable rules are saved in `models/decision_tree_rules.txt`; a top-feature importance plot is saved in `models/feature_importances.png`.

## Week 3 Day 4: SVM and KNN

Run `python models/train_svm_knn.py` to compare an RBF-kernel Support Vector Machine with a 5-neighbor KNN classifier. Both receive the shared train-fitted, standardized and encoded features and the chronological holdout. The script prints accuracy, F1, and a classification report, saves holdout predictions, and appends comparable metrics to `models/results.csv`. The lesson notebook is at `notebooks/week3_day4_svm_knn.ipynb`.

Observed holdout results: RBF SVM reached **0.755 accuracy** and **0.832 F1**; five-neighbor KNN reached **0.660 accuracy** and **0.747 F1**. Both used the same 584-row training split and 147-day holdout.

## Week 3 Day 5: Hyperparameter tuning

Run `python models/train_hyperparameter_tuning.py` to tune SVM and KNN using forward-chaining `TimeSeriesSplit` cross-validation on the 584 training rows. GridSearchCV searches RBF-SVM `C` and `gamma`; RandomizedSearchCV searches KNN neighbor count, weighting, and metric. The selected estimators are evaluated once on the untouched 147-day holdout, with predictions, metrics, best parameters, and fitted artifacts saved in `models/` and `data/`.

Observed tuned holdout results: RBF SVM selected `C=10` and `gamma=scale`, reaching **0.796 accuracy** and **0.866 F1**. Randomized KNN selected 23 neighbors with Euclidean distance and uniform weights, reaching **0.687 accuracy** and **0.772 F1**. Cross-validation and holdout scores are kept separate.

## Week 4 Day 1: Model evaluation metrics

Run `python models/evaluate_classification_metrics.py` to measure binary-demand accuracy, precision, recall, F1, ROC-AUC, and average precision on the 147-day chronological holdout. It compares 0.40, 0.50, 0.60, and 0.70 probability thresholds and saves the confusion matrix, ROC, precision-recall, and holdout-prediction artifacts. The [evaluation-metrics notebook](./notebooks/week4_day1_model_evaluation_metrics.ipynb) provides the reproducible classification-analysis workflow.

At the default 0.50 threshold, the logistic baseline achieved **0.884 accuracy**, **0.934 precision**, **0.927 recall**, **0.931 F1**, **0.920 ROC-AUC**, and **0.983 average precision**. The threshold sweep showed higher recall at 0.40 and higher precision at 0.70.

## Week 4 Day 2: Bias-variance tradeoff and regularization

Run `python models/analyze_bias_variance.py` to compare logistic L1 and L2 regularization and plot learning curves. Cross-validation uses forward-chaining `TimeSeriesSplit`, keeping later holdout dates unseen until final evaluation. Lower `C` means stronger regularization; L1 can reduce coefficients to zero, while L2 shrinks coefficients without removing features.

The comparison shows L1 `C=1.0` reached **0.878 holdout accuracy** and **0.927 F1** with 27 zero coefficients. L2 `C=1.0` reached **0.884 accuracy** and **0.931 F1** with no exact zero coefficients.

## Week 4 Day 3: Model serialization

Run `python models/serialize_model.py` to train and save the selected logistic demand classifier in both joblib and pickle formats. The script also reloads each artifact, compares predictions against the in-memory estimator, and writes a serving smoke-test record. Serialization preserves the estimator, fitted preprocessor, feature names, target threshold, and training metadata together in `models/serialized_model.joblib` and `models/serialized_model.pkl`.

## Week 4 Day 4: FastAPI model serving

Run `python -m uvicorn api.model_api:app --reload` to start the bike-demand prediction API. `GET /health` reports artifact availability and model status, while `POST /predict` accepts one raw daily bike-share record and returns the high-demand label, probability, and training-period threshold. The endpoint reloads `models/best_model.pkl`, applies the saved fitted preprocessor, and rejects missing or invalid request fields. Run `python models/test_model_api.py` for a local request smoke test.

## Week 4 Day 5: Sentiment classifier capstone

Run `python models/train_sentiment_classifier.py` to train TF-IDF + Logistic Regression and TF-IDF + Random Forest sentiment models on `data/sentiment_reviews.csv`. The script performs a stratified 70/30 holdout, prints accuracy and macro F1, saves confusion matrices and predictions, and exports both joblib pipelines. The 60-row educational corpus is intentionally small, so results are not claimed to generalize. Random Forest reached **0.444 accuracy** and **0.424 macro F1**; Logistic Regression reached **0.278 accuracy** and **0.265 macro F1** on the observed split. `POST /sentiment` serves the serialized Logistic sentiment pipeline.

## Week 6: Responsible AI — Bias, Fairness & Transparency

Run `python models/responsible_ai_report.py` to measure operational subgroup selection rates for weather and working-day groups and to inspect coefficient-based contributions for the first holdout row. The report is saved to `models/responsible_ai_report.json`. It explicitly states that protected demographic fields are absent, so demographic or intersectional fairness cannot be established from this dataset. The notebook is `notebooks/week6_responsible_ai_bias_fairness_transparency.ipynb`, and the [model card](./models/model_card.md) includes responsible-AI cautions.

## Week 6 Day 1: LangChain chains, prompts, and memory

Install the requirements, install Ollama, then run `ollama pull llama3.2`. Run `python -m models.langchain_chain_lesson` to test five inputs through a `PromptTemplate → ChatOllama → StrOutputParser` chain, retain five conversation turns with `ConversationBufferMemory`, and execute three calculator/search-stub agent tasks. Set `OLLAMA_MODEL` to use another locally available Ollama model. The chain and memory tests use a deterministic fake model, so they do not require a running Ollama server: `python -m unittest discover -s tests -p "test_langchain*.py" -v`.

## Week 6 Day 2: LangChain memory and conversation history

Run `python models/langchain_memory_lesson.py` to demonstrate five retained conversation turns, a calculator tool, and a web-search stub. Run `python -m unittest tests.test_langchain_memory_lesson -v` for focused memory and tool tests. The Flask lesson routes are available at `/candidate/learn/lesson/673` and `/candidate/learn/lesson/674`; completion state is stored in the browser.

## Week 6 Day 3: LangChain tools and agents

Open `/candidate/learn/lesson/675` in the Flask app for the tools-and-agents lesson. `models/langchain_tools_agents.py` builds a LangChain agent with calculator and web-search-stub tools. Run `python -m models.langchain_tools_agents` for three offline tool-call examples, or add `--ollama` to use the local model for tool selection. The lesson playground's Run button calls the offline demo at `/api/lesson/675/run`. Run `python -m unittest discover -s tests -p "test_langchain_tools*.py" -v` for agent and route checks.

## Week 3 Day 4: Selected model

Run `python models/train_best_model.py` to select the highest-F1 model from `models/results.csv` and refit its implementation on all 731 available labeled days. Logistic Regression is selected with a chronological holdout F1 of **0.931** (accuracy **0.884**); that score is from model selection before refitting, not from the final all-data artifact. The final estimator and fitted preprocessing transformer are saved together as `models/best_model.pkl`. The accompanying [model card](./models/model_card.md) documents data, metrics, intended use, and limitations; the mentor review gate remains for review.

## Week 3 Day 5: Enhancement proposal

The [tool-use enhancement plan](./docs/week3_enhancement_plan.md) proposes adding a local, validated demand-prediction tool to the researcher/writer/reviewer hand-off. Its measurable success criteria are targets, not achieved results. This proposal is not implemented: **mentor approval is pending, and Week 4 work must wait for that approval.**

## Day 1 screenshot

![Week 1 Foundation app running](./assets/week1-foundation.png)

## Notes

The three specialist roles are deterministic local Python stages, not external LLM agents. This keeps the analysis reproducible and does not require API credentials.
