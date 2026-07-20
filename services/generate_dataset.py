"""
generate_dataset.py
--------------------
One-off utility that synthesizes 'historical_debates.csv'.

Why synthetic data at all: we don't have access to a real corpus of
human-graded debate transcripts, so we simulate one with a plausible
underlying relationship between text statistics and a human-assigned
persuasiveness score (1-10). The generative formula below intentionally
mirrors the features extracted in mlJudge.extract_NLP_features(), so the
RandomForestRegressor has real signal to learn from instead of pure noise.

Run once: `python services/generate_dataset.py`
It writes historical_debates.csv to the project root.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N_ROWS = 300


def synthesize_row():
    # word_count: debate turns are usually 40-260 words
    word_count = int(np.clip(np.random.normal(140, 55), 20, 320))

    # complexity_score: average word length (a cheap proxy for vocabulary
    # sophistication) - typically 3.5 to 7.5 characters/word
    complexity_score = float(np.clip(np.random.normal(5.2, 0.9), 3.0, 8.5))

    # sentiment: -1 (very negative/aggressive) to +1 (very positive/agreeable)
    sentiment = float(np.clip(np.random.normal(0.0, 0.4), -1.0, 1.0))

    # exclamation_count: rhetorical emphasis / aggression markers
    exclamation_count = int(np.clip(np.random.poisson(1.2), 0, 8))

    # unique_word_ratio: vocabulary richness (unique / total words)
    unique_word_ratio = float(np.clip(np.random.normal(0.68, 0.1), 0.35, 0.95))

    # --- Ground truth human_persuasiveness_score (1-10) ---
    # Humans tend to reward: moderate-to-long, well-structured (high
    # complexity + vocabulary richness) arguments with controlled tone.
    # Extremely short or extremely shouty (exclamation-heavy) arguments
    # tend to score lower.
    score = (
        3.0
        + 2.5 * np.tanh(word_count / 150)          # rewards substance, saturates
        + 1.3 * (complexity_score - 5.0) / 2.0      # rewards vocabulary sophistication
        + 1.5 * unique_word_ratio                   # rewards non-repetitive language
        - 0.35 * exclamation_count                  # penalizes shouty rhetoric
        + 0.8 * sentiment                            # mild reward for constructive tone
        + np.random.normal(0, 0.6)                   # human-rater noise
    )
    score = float(np.clip(score, 1.0, 10.0))

    return {
        "word_count": word_count,
        "complexity_score": round(complexity_score, 3),
        "sentiment": round(sentiment, 3),
        "exclamation_count": exclamation_count,
        "unique_word_ratio": round(unique_word_ratio, 3),
        "human_persuasiveness_score": round(score, 2),
    }


def main():
    rows = [synthesize_row() for _ in range(N_ROWS)]
    df = pd.DataFrame(rows)
    out_path = "historical_debates.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
