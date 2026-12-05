# Short viva guide

Read this alongside the notebook and follow the functions in `sentiment.py`, `train_ml.py` and `train_bert.py`.

**What is the problem?**  
Predict whether an airline tweet is negative, neutral or positive. The main question is whether translating emojis into useful words helps sentiment classification.

**What are the three variants?**  
I removes emojis and uses no balancing. II replaces emojis with standard descriptive words and balances the training features. III uses sentiment words for known emojis and also balances the training features.

**Is our dictionary the paper's EMOJIXT?**  
No. The full 250-emoji dictionary is not included in the supplied paper. Our fixed dictionary is an inspectable approximation, and unknown emojis use their descriptive names. The distinction is stated in the notebook.

**What preprocessing is used?**  
Remove URLs and mentions; handle emojis before punctuation removal; lowercase; remove digits and punctuation. Traditional ML also uses stopword removal, lemmatization and stemming. Negation is preserved. BERT keeps natural words and uses its own WordPiece tokenizer.

**What is TF-IDF?**  
It gives a larger weight to words that are useful in a tweet but not common across all tweets. Here words and two-word phrases are used.

**What is Word2Vec?**  
It learns a numeric vector for each word from training tweets. We use 300 dimensions and average the available word vectors to represent a tweet. Evaluation tweets are not used to train embeddings.

**What is SMOTE?**  
It creates synthetic minority-class feature vectors between a training point and its nearby points. It is applied to training numeric features only, never to evaluation data.

**Why not use SMOTE on BERT token IDs?**  
Token IDs identify discrete vocabulary items. An interpolated ID is not a meaningful synthetic sentence. We use class-balanced sampling of real training tweets for BERT variants II/III and state this difference from the paper.

**How is leakage avoided?**  
Repeated exact texts and conflicting-label texts are handled before splitting. Feature learning and SMOTE happen within training. The holdout data is not balanced. Annotation-derived columns are not features. The champion is chosen by validation macro F1.

**What are the splits?**  
Traditional ML: 80% training and 20% testing, with an internal validation split for selection. BERT: 80% training, 10% validation and 10% testing. All are stratified with seed 42.

**Why report macro F1?**  
Negative tweets are the majority. Macro F1 gives each class equal weight, so poor neutral or positive performance is not hidden by the large negative class.

**What does MLflow store?**  
Run parameters, scores, prediction reports, confusion matrices and trained models. The best traditional model is also registered as `AirlineSentimentBestML` with the alias `champion`.

**Which traditional configuration was selected?**  
LR with TF-IDF, variant III. Its test accuracy is 79.76% and macro F1 is 0.7455. Selection used validation macro F1, so it need not be the row with the highest test accuracy.

**What are the BERT results?**  
Variant I: 84.11%; II: 83.14%; III: 81.12% accuracy. These are real full-dataset runs, but each used one epoch on a CPU. The paper used ten epochs and reported 85%, 91% and 92%. We do not claim those results were reproduced.

**Why do our results differ?**  
The emoji dictionary, duplicate handling, some model settings, BERT balancing and number of epochs differ. The paper also leaves several settings unspecified. A single experiment cannot identify which difference caused each score gap.

**Do emojis always help?**  
No. The result depends on the classifier, feature representation and replacement words. Emojis can be ambiguous. Also, changing balancing at the same time makes it difficult to attribute a change only to emojis. That is why two extra balancing runs are included.

**What would you improve next?**  
Obtain the authors' exact dictionary and implementation, run all ten BERT epochs with a GPU, and repeat over several random seeds.
