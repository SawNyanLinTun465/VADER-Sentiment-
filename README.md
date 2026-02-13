# VADER Sentiment Analysis (Python)

A small, beginner-friendly project that runs sentiment analysis using **VADER (Valence Aware Dictionary and sEntiment Reasoner)**.

## What this project does
- Loads a CSV dataset of text samples
- Uses VADER to calculate sentiment scores
- Outputs:
  - `neg`, `neu`, `pos`, `compound`
  - a simple label: **positive / neutral / negative**
- Saves results to a new CSV file

## Folder structure
```
vader-sentiment-demo/
├─ README.md
├─ requirements.txt
├─ src/
│  └─ vader_sentiment.py
└─ data/
   └─ test_dataset.csv
```

## Setup

### 1) Create & activate environment (optional)
```bash
python -m venv .venv
# mac/linux
source .venv/bin/activate
# windows
# .venv\Scripts\activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/vader_sentiment.py --input data/test_dataset.csv --output data/results.csv
```

## Output
The script produces `data/results.csv` with these columns:
- `id`, `text`
- `neg`, `neu`, `pos`, `compound`
- `label`

## Notes
- Label rules:
  - compound >= 0.05 → positive
  - compound <= -0.05 → negative
  - otherwise → neutral
