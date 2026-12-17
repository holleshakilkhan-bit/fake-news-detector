# 📰 Fake News Detector — AI Project

A fake-news classification project by **Shakil Khan (ShakilKhan11265)** — AI Developer & SaaS Builder, Jessore, Bangladesh.

> ⚠️ **Honest note:** This repo contains (1) a **BERT training script** you run yourself on a real dataset, and (2) a **rule-based demo web page** that only checks surface text signals. The demo is **not** a trained AI model and cannot prove whether news is true or false. No accuracy is claimed anywhere — measure it yourself on a held-out test set.

## What's inside

| File | What it does |
|---|---|
| `train_bert.py` | Fine-tunes pre-trained BERT (`bert-base-uncased`) for FAKE (0) / REAL (1) classification with Hugging Face Transformers |
| `index.html` | Standalone demo page — paste a headline/article, it flags risk signals (sensational words, ALL CAPS, excessive punctuation, no source, clickbait phrases, emotional language) and gives a risk score |
| `requirements.txt` | Python dependencies |
| `sample_data.csv` | Tiny example showing the expected CSV format (illustration only — far too small to train on) |

## Why BERT?

BERT (Bidirectional Encoder Representations from Transformers) is an open-source NLP model pre-trained on huge text corpora. Instead of training from scratch, we load BERT and add one classification layer on top, then fine-tune on labeled fake/real news. That transfer-learning approach needs far less data and compute than a model built from zero.

For **Bangla** news, swap the base model:
```bash
python train_bert.py --train data/train.csv --test data/test.csv --model csebuetnlp/banglabert
```

## Datasets (download yourself — not bundled)

- **Fake News Dataset — IEEE DataPort**: https://ieee-dataport.org/open-access/fake-news-dataset
- **Fake and Real News Dataset (Kaggle)** — `Fake.csv` / `True.csv`: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- **LIAR dataset** (fact-checked statements): https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
- **BanFakeNews** (Bangla fake news): https://github.com/csebuetnlp/banglabert — see linked resources, or search "BanFakeNews dataset"

Prepare CSVs with exactly two columns — `text,label` where **0 = FAKE, 1 = REAL**:

```csv
text,label
"SHOCKING!!! You won't believe what happened next...",0
"The central bank announced interest rates remain unchanged, officials said.",1
```

Split into `data/train.csv` (80%) and `data/test.csv` (20%) **before** training, and never evaluate on training data.

## Run steps

### 1. Demo web page (no install)
Open `index.html` in any browser. Paste text → **Check Signals**. Works offline, sends nothing anywhere.

### 2. BERT training (Python)
```bash
cd fake-news-detector
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

mkdir data   # put train.csv and test.csv here (see Datasets above)
python train_bert.py --train data/train.csv --test data/test.csv --epochs 3
```

A GPU is strongly recommended (free option: Google Colab). On CPU, fine-tuning BERT can take many hours.

### 3. Predict with your trained model
```bash
python train_bert.py --predict "Paste a news headline here" --output-dir ./bert-fake-news
```

## How to judge the result honestly

- Report accuracy / precision / recall / F1 **on the test set only** (the script prints a classification report).
- A model trained on one dataset (e.g. US politics) often fails on another topic, language, or time period — test on news like what you'll actually check.
- High confidence ≠ truth. Always cross-check with trusted sources (e.g. Reuters, AP, Prothom Alo, BBC Bangla) and fact-checkers before sharing.

## Limitations

- The demo page uses simple heuristics — real fake news can look calm and professional, and real news can use strong headlines. It teaches *signals to investigate*, nothing more.
- BERT has a 512-token limit; long articles are truncated.
- Datasets carry their own biases (topic, source, date). Your model inherits them.

## Author

**Shakil Khan (ShakilKhan11265)** · AI Developer | SaaS Builder · Founder, SmartLekha AI
- Portfolio: https://shakilkhan11265.netlify.app/
- GitHub: https://github.com/holleshakilkhan-bit
- SmartLekha AI: https://smartlekha-ai.vercel.app
- WhatsApp: 01748444840
