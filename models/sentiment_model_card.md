# Sentiment Classifier Model Card

## Model

- Task: classify short review text as negative, neutral, or positive.
- Primary pipeline: TF-IDF word/bi-gram features plus Logistic Regression.
- Comparison pipeline: TF-IDF word/bi-gram features plus Random Forest.
- Data: local 60-row educational corpus in `data/sentiment_reviews.csv`.
- Split: stratified 70/30 holdout, with 42 training and 18 test rows.

## Results

- Logistic Regression: 0.278 accuracy, 0.265 macro F1.
- Random Forest: 0.444 accuracy, 0.424 macro F1.

These scores describe this deliberately small corpus and do not establish real-world generalization.

## Intended use

The model is suitable for a reproducible training, evaluation, and API-serving demonstration. It is not a production social-content or moderation system.

## Limitations

- Small vocabulary and corpus.
- Handwritten synthetic examples.
- No domain-specific lexicon or external pretrained language model.
- No independent production validation set.
- Predictions should not be used for consequential decisions.
