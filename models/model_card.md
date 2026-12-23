# Model Card: Daily Bike-Share High-Demand Classifier

## Model

- **Name:** Logistic Regression baseline (`logistic_regression_baseline`)
- **Task:** classify a day as high demand when its total rentals (`cnt`) are at or above the median of the model's training rows.
- **Selected by:** highest F1 score among the comparable Week 3 classifiers.
- **Selection score:** holdout F1 = 0.931, accuracy = 0.884, on the latest 147 days (2012-08-07 through 2012-12-31). These metrics were measured before full-data refitting; they are not scores from the final refit.
- **Final refit:** all 731 daily rows from 2011-01-01 through 2012-12-31. The resulting in-sample threshold is 4,548 rentals/day.
- **Artifact:** `models/best_model.pkl`, containing the logistic estimator, fitted preprocessing transformer, threshold, feature names, training dates, and selection metadata.

## Data and preprocessing

The source is the UCI Bike Sharing daily dataset (`data/cleaned_dataset.csv`). Predictors include calendar, season, working-day, and weather fields plus engineered calendar/weather features. Numeric inputs are standardized and categorical values are one-hot encoded. The target and target components (`cnt`, `casual`, and `registered`) and record identifier (`instant`) are excluded from predictors.

## Intended use

This is a Week 3 educational classifier for exploring bike-share demand patterns. It is not a production capacity-planning service; predictions require inputs in the original dataset schema so the saved preprocessor can derive the same features.

## Limitations and cautions

- The dataset covers one city and two years; performance may not generalize to other cities, seasons, or future policy/weather patterns.
- The high-demand threshold is a dataset-relative median, not a business-defined service-level threshold.
- The chronological holdout is relatively short and contains a class imbalance (123 high-demand vs. 24 lower-demand days); report both accuracy and F1 rather than accuracy alone.
- The holdout F1 is a model-selection score; the estimator was subsequently refit on all rows, so no independent test set remains for evaluating that final artifact.
- The model describes a binary category and does not forecast exact rental counts or establish causal relationships.

## Responsible AI review

- Subgroup fairness is evaluated for weather and working-day groups, with transparent group sizes and positive-prediction selection rates.
- Disparate-impact values are relative to the largest reference selection rate and are screening indicators, not proof of discrimination.
- The dataset contains no self-reported protected demographic field, so protected-attribute fairness and intersectional disparities cannot be established.
- The final model is an educational classifier and must not be used to make hiring, lending, legal, or other consequential decisions.
- The model should be retrained and re-evaluated if deployed to a new city, season, or policy context.
