# Week 3 Day 5: Proposed Tool-Use Enhancement

## Proposal

Add a local, explicitly invoked bike-demand prediction tool to the existing researcher → writer → reviewer workflow. The researcher would pass a daily record to the saved Week 3 model bundle, receive a high-demand label, probability, and threshold, and pass those returned values to the writer. The reviewer would verify that the report uses the tool result and does not present a classification as an exact rental-count forecast or causal explanation.

This is a deterministic Python tool integration, not an autonomous LLM agent or an external model/API call. It reuses the full-data refit in `models/best_model.pkl`; this proposal does not claim that refitting improved predictive performance.

## Success measures (targets, not achieved)

- **Target:** 20/20 representative daily records produce a schema-valid result containing the model name, high-demand label, probability in `[0, 1]`, and the saved demand threshold.
- **Target:** invalid or incomplete inputs fail with a clear validation error rather than producing a report.
- **Target:** the workflow's reviewed output accurately reflects the returned label and probability, and retains the existing no-causality caveat.
- **Not a target:** improving model accuracy or claiming generalization beyond the existing single-city dataset.

These are proposed acceptance criteria only. The tool has not been implemented or evaluated.

## Proposed files and data

- `ai_ml/prediction_tool.py` (new): load the saved bundle and expose a validated, local prediction function.
- `ai_ml/specialists.py`: connect the function to the researcher/writer/reviewer hand-off without changing the existing descriptive analysis.
- `tests/test_prediction_tool.py` (new): test valid and invalid inputs and the returned result shape.
- `README.md`: document how to use the tool and distinguish model classification from a numeric rental forecast.
- `models/best_model.pkl`: existing fitted model/preprocessor bundle; do not retrain it as part of this enhancement.
- `data/cleaned_dataset.csv`: existing UCI Bike Sharing daily data, used only to select representative test records.

Use the project's existing pandas, scikit-learn, and joblib dependencies; use Python's standard `unittest` for tests so this proposal does not require adding a test dependency.

## Subtasks (estimates)

1. Implement the bundle-loading prediction function and validate the expected input fields and result values — **up to 90 minutes**.
2. Connect the tool result to the existing specialist hand-off and keep the output wording within the classifier's intended scope — **up to 90 minutes**.
3. Add unit tests for representative records, invalid input, and result validation; document the usage and run the focused tests — **up to 90 minutes**.

## Approval gate

**Status: Pending mentor approval.** Do not begin these implementation subtasks or start Week 4 until the mentor has reviewed and approved this plan. Record the mentor's decision before proceeding; no approval is implied by writing or submitting this proposal.
