# sentiment-lstm

A 2-layer Bi-LSTM with attention that classifies IMDB movie reviews as positive or negative and shows which words swayed each prediction.

![attention heatmap](results/heatmap_1.png)

## Result

Verified CPU run: 3,000 training reviews, 1,000 test reviews, 3 epochs, learned embeddings.

| Metric (1,000 test reviews) | Value |
|---|---|
| Accuracy | 74.7% |
| F1 | 0.749 |
| ROC AUC | 0.821 |

Details in `results/README_RESULTS.md` and `results/metrics_final.json`. The full 25k-review run has not been done yet; this architecture usually reaches 86–88% on IMDB, but that number is not measured here.

## Model

- Vocabulary 20k, reviews cut to 250 tokens
- Embeddings learned (128-d) or GloVe (100-d, about 70% vocabulary coverage)
- 2-layer bidirectional LSTM, 128 units, dropout 0.5
- Bahdanau attention with a masked softmax, so padding gets no weight

## Run

```
pip install -r requirements.txt
python run.py                          # learned embeddings, full 25k train
python run.py --glove --glove_dim 100  # needs embeddings/glove.6B.100d.txt (download_glove.py)
streamlit run app.py                   # demo: darker red = more attention
```

`results/` holds the confusion matrix, training curves and attention heatmaps.
