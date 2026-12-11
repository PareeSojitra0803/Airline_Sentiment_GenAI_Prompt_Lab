# Dataset

Download the **Twitter US Airline Sentiment** dataset (Crowdflower/Kaggle) and place its original CSV here as:

`Tweets.csv`

The notebook expects these columns:
- `airline_sentiment` — positive / neutral / negative
- `text` — tweet text

The PR requires a held-out sample of 30 tweets: 10 per sentiment class, selected with `random_state=42`. Few-shot examples must be drawn from outside this held-out sample.

Do not create or label synthetic tweets as if they came from the Kaggle dataset. If the original dataset is unavailable, record that limitation.
