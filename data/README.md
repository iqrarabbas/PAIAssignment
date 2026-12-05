# Dataset

`Tweets.csv` is the Twitter US Airline Sentiment dataset used in the paper.

- Original source: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- Downloaded CSV mirror: https://raw.githubusercontent.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/master/Tweets.csv
- Expected size: 14,640 rows, with `text`, `airline_sentiment`, and `tweet_id` columns.

Only tweet text is used as input. Sentiment confidence, negative reasons, and other annotation-derived columns are not features. The notebook records the file checksum, class counts, and split details.

The original file is retained. The experiment keeps one copy of each exact tweet text and excludes texts with conflicting labels before splitting. This prevents exact duplicate tweets from appearing in both training and evaluation sets.
