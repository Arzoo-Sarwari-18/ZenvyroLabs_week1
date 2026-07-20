"""
mlJudge.py
----------
The 'Predictive Regression Model' half of the assignment.

Responsible for:
  1. Turning raw debate text into numeric NLP features
     (extract_NLP_features).
  2. Training a RandomForestRegressor on historical (synthetic)
     human-graded debates (train_model).
  3. Scoring a live debate turn with the trained model
     (predict_score).
"""

import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Tiny, dependency-free sentiment lexicon. We deliberately avoid pulling in
# NLTK/VADER here to keep the project install-light; swap this out for
# nltk.sentiment.vader.SentimentIntensityAnalyzer if you want a stronger
# signal (see the README bonus note).
_POSITIVE_WORDS = {
    "good", "great", "strong", "clearly", "benefit", "benefits", "improve",
    "improves", "progress", "innovation", "opportunity", "opportunities",
    "effective", "success", "successful", "positive", "advantage",
    "advantages", "growth", "solution", "solutions", "agree", "support",
}
_NEGATIVE_WORDS = {
    "bad", "wrong", "fail", "fails", "failure", "flawed", "risk", "risks",
    "dangerous", "harm", "harmful", "worse", "problem", "problems",
    "threat", "threats", "collapse", "crisis", "false", "disagree",
    "reject", "never", "no",
}

# Feature order is load-bearing: train_model() and predict_score() must
# build the feature vector in exactly this order, since that is the order
# the sklearn model is fit on.
FEATURE_ORDER = [
    "word_count",
    "complexity_score",
    "sentiment",
    "exclamation_count",
    "unique_word_ratio",
]


class DebateRegressionJudge:
    def __init__(self):
        self.model = None  # populated by train_model()
        self.is_trained = False

    # Feature extraction
    def extract_NLP_features(self, text: str) -> dict:
        """
        Machine Learning models require NUMBERS, not text.
        Convert the raw text into mathematical features.
        """
        if not text or not text.strip():
            return {
                "word_count": 0,
                "complexity_score": 0.0,
                "sentiment": 0.0,
                "exclamation_count": 0,
                "unique_word_ratio": 0.0,
            }

        # Basic tokenization: strip punctuation for word-level stats, but
        # keep raw text around for punctuation-driven signals (e.g. '!').
        words = re.findall(r"[A-Za-z']+", text)
        word_count = len(words)

        # complexity_score: average characters-per-word. A crude but
        # standard proxy for reading/vocabulary complexity (similar in
        # spirit to metrics like the Automated Readability Index).
        complexity_score = (
            sum(len(w) for w in words) / word_count if word_count else 0.0
        )

        # unique_word_ratio: vocabulary richness (type-token ratio).
        unique_word_ratio = (
            len(set(w.lower() for w in words)) / word_count if word_count else 0.0
        )

        # sentiment: simple lexicon-based polarity in [-1, 1].
        lowered = [w.lower() for w in words]
        pos_hits = sum(1 for w in lowered if w in _POSITIVE_WORDS)
        neg_hits = sum(1 for w in lowered if w in _NEGATIVE_WORDS)
        total_hits = pos_hits + neg_hits
        sentiment = (pos_hits - neg_hits) / total_hits if total_hits else 0.0

        exclamation_count = text.count("!")

        return {
            "word_count": word_count,
            "complexity_score": round(complexity_score, 3),
            "sentiment": round(sentiment, 3),
            "exclamation_count": exclamation_count,
            "unique_word_ratio": round(unique_word_ratio, 3),
        }

    # Training
    def train_model(self, dataset_path: str) -> dict:
        """
        Trains the Regression Model to predict human_persuasiveness_score
        from the numeric NLP features above.
        """
        print(f"Loading dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)

        missing = [c for c in FEATURE_ORDER + ["human_persuasiveness_score"] if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        X = df[FEATURE_ORDER].values
        y = df["human_persuasiveness_score"].values

        # Hold back 20% of the data purely for evaluation, never seen
        # during .fit(), so the reported MSE/R^2 reflect generalization
        # rather than memorization.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # RandomForestRegressor over a plain LinearRegression because the
        # relationship between rhetoric features and persuasiveness is
        # unlikely to be purely linear (e.g. diminishing returns on
        # word_count, interaction effects between complexity and
        # exclamation_count).
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            random_state=42,
        )
        self.model.fit(X_train, y_train)
        self.is_trained = True

        predictions = self.model.predict(X_test)
        mse = float(mean_squared_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))

        print(f"Model Trained! MSE={mse:.4f} R2={r2:.4f}")

        return {
            "mse": round(mse, 4),
            "r2_score": round(r2, 4),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }

    # Inference
    def predict_score(self, text: str) -> float:
        """
        Called live during the AI debate to judge an LLM's argument.
        """
        if self.model is None:
            raise Exception("Model is not trained yet! Call train_model() first.")

        features = self.extract_NLP_features(text)
        feature_vector = np.array([[features[f] for f in FEATURE_ORDER]])

        raw_score = float(self.model.predict(feature_vector)[0])
        # Clamp to the documented 1-10 rating scale.
        return round(float(np.clip(raw_score, 1.0, 10.0)), 2)
