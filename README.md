# Product Category Classification

Predict one of six product categories from a product title and a review. A word TF-IDF model with a linear SVM achieved **0.9643 and 0.9653 balanced accuracy on two local validation splits**. Title alone was already a strong baseline. The largest remaining gap was on previously unseen titles.

![Balanced accuracy on previously seen and new titles](results/title_slices.png)

## Data and architecture

The PMLDL Week 5 Kaggle task supplies title, review, rating and helpfulness fields. Removing exact duplicates across the selected features and label reduced 40,000 training rows to 39,606. Missing title and review strings were filled with empty strings. Lowercased, whitespace-normalized title–text pairs formed the split groups. The final model predicts from title and text alone.

Two separate word unigram/bigram TF-IDF vocabularies feed a LinearSVC. Vocabulary and IDF are fitted on the training partition. The experiments compared individual text fields, five numeric rating/helpfulness features, regularization and class weighting. The neural alternative shared a 64-dimensional mean EmbeddingBag over the two text fields, concatenated their pooled representations and trained a classification head.

## Results and limitations

| Model and features | First split balanced accuracy |
|---|---:|
| Constant prediction | 0.1667 |
| LinearSVC, review | 0.8432 |
| LinearSVC, title | 0.9576 |
| LinearSVC, title + review | 0.9639 |
| LinearSVC, title + review + numeric | 0.9636 |
| EmbeddingBag, title + review | 0.9408 |
| Tuned LinearSVC, title + review | **0.9643** |

The experiment took the first fold from each of two shuffled, stratified five-way group partitions (seeds 42 and 43). The tuned model used `C=3` and balanced class weights. Both split scores informed the final variant selection. They are overlapping local validation estimates, not an untouched test result or a five-fold average. Duplicate pairs stay together, but different reviews can share a product title across partitions. On the first split the tuned model scored 0.9901 on previously seen titles and 0.9184 on new titles.

The original pipeline produced 2,000 submission rows after refitting on all cleaned training examples. Kaggle leaderboard score and position remain unverified. [Feature and title-slice results](results/experiments.csv) · [Second split](results/split_comparison.csv) · [Parameter sweep](results/linear_tuning.csv) · [Neural training history](results/neural_history.csv)

## Run

From the repository root, using an isolated Python environment:

```bash
python -m pip install -r requirements.txt
python smoke.py
```

The smoke check fits the same two-column pipeline to synthetic reviews. For the full comparison, use your own authorized copy of the competition's `train.csv` and `test.csv` under `data/`. Training expects Title, Text, Score, Helpfulness and Category; prediction expects ID and the four feature columns. Helpfulness uses the original numerator/denominator string format. Run `jupyter lab experiment.ipynb` and execute in order. The training stages and final refit create local outputs under `runs/`. [Competition and access rules](https://www.kaggle.com/competitions/pmldl-2026-lab-5-classify-product-reviews/rules)

## Provenance

The notebook and pipeline are curated from the completed PMLDL Week 5 solution. Comparative tables and neural history are copied from the original artifacts. The run summary retains model settings and outcomes and omits the course grading threshold. The figure is drawn from the archived slice scores. Course prompts, example reviews, vocabulary, per-row predictions and trained artifacts are excluded. The study measures content classification; it contains no user-level recommendation or behavioral evaluation.
