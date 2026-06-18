# OptiASAR — College Review Sentiment Analyser
## Aspect-Based Sentiment Analysis · BiLSTM-GRU · NER-BERT · Multi-Head Attention

---

## Project Structure

```
optiasar/
├── train.py                  ← Training pipeline (converts notebook → local script)
├── api.py                    ← FastAPI backend (serves predictions)
├── setup.sh                  ← One-shot Mac M1 installer
├── requirements.txt
├── data/
│   └── collegereview2023.csv ← Your dataset
├── models/                   ← Auto-created after training
│   ├── optiasar_model.keras
│   ├── keras_tokenizer.pkl
│   ├── label_encoder.pkl
│   └── config.json
└── frontend/
    └── index.html            ← Web UI
```

---

## Step-by-Step Terminal Instructions (Mac M1/M2)

### Step 0 — Prerequisites

Make sure you have Python 3.10+ installed. Check with:
```bash
python3 --version
```

If you don't have it:
```bash
# Install Homebrew first (if needed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Then install Python
brew install python@3.11
```

---

### Step 1 — Navigate to the project folder

```bash
cd ~/Desktop/optiasar        # or wherever you placed the folder
```

---

### Step 2 — Run the setup script (installs everything)

```bash
bash setup.sh
```

This installs:
- `tensorflow-macos` + `tensorflow-metal` (Apple Silicon GPU)
- `torch` (PyTorch for M1)
- `transformers` (HuggingFace / DistilBERT)
- `fastapi`, `uvicorn` (backend)
- `nltk`, `spacy`, `scikit-learn`, `pandas` (NLP/ML)

**This takes 5–10 minutes on first run.** Wait for it to finish.

---

### Step 3 — Activate the virtual environment

```bash
source .venv/bin/activate
```

You'll see `(.venv)` in your terminal prompt. Do this every time you open a new terminal.

---

### Step 4 — Train the model

```bash
python train.py --csv data/collegereview2023.csv
```

Optional flags:
```bash
python train.py --csv data/collegereview2023.csv --epochs 50 --batch 32
```

**What happens:**
1. Loads the CSV
2. Preprocesses all reviews (tokenize, lemmatize, stopword removal)
3. Extracts 6 college aspects (Academics, Placement, Campus, Fees, Student Life, Overall)
4. Runs NER with spaCy (detects ORG, GPE, PERSON, etc.)
5. Generates BERT embeddings via DistilBERT (uses Apple MPS GPU if available)
6. Trains the OptiASAR model (BiLSTM-GRU + Multi-Head Self-Attention)
7. Saves all artifacts to `models/`

**Expected training time on M1:**
- ~10–20 min for BERT embeddings (13K reviews)
- ~10–20 min for model training (30 epochs)

---

### Step 5 — Start the API server

```bash
python api.py
```

You'll see:
```
🚀  OptiASAR API starting at http://localhost:8000
   Frontend  : http://localhost:8000
   API docs  : http://localhost:8000/docs
```

---

### Step 6 — Open the web app

Open your browser and go to:
```
http://localhost:8000
```

---

## API Endpoints

| Method | Endpoint        | Description                    |
|--------|-----------------|--------------------------------|
| GET    | `/`             | Web frontend                   |
| GET    | `/health`       | API status                     |
| GET    | `/aspects`      | List all aspects               |
| POST   | `/predict`      | Single prediction              |
| POST   | `/predict/batch`| Batch predictions (max 20)     |
| GET    | `/docs`         | Interactive API docs (Swagger) |

### Example API call

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "The faculty is excellent. Placements are great but fees are too high.", "aspect": "auto"}'
```

Response:
```json
{
  "aspect": "academics",
  "sentiment": "Positive",
  "confidence": 87.3,
  "probabilities": {
    "Negative": 4.2,
    "Neutral": 8.5,
    "Positive": 87.3
  },
  "detected_aspect": "academics"
}
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `source .venv/bin/activate` first |
| `Model not found` error in api.py | Run `python train.py` first |
| BERT embedding very slow | Normal on CPU; M1 MPS is auto-used if available |
| Port 8000 already in use | `lsof -i :8000` then `kill -9 <PID>` |
| TensorFlow not finding MPS | Install `tensorflow-metal`: `pip install tensorflow-metal` |

---

## Aspects Covered

| Aspect | Keywords |
|--------|----------|
| Academics | professor, faculty, teaching, exam, syllabus… |
| Placement | job, salary, package, recruiter, internship… |
| Campus | lab, library, hostel, wifi, infrastructure… |
| Fees | fee, scholarship, expensive, affordable… |
| Student Life | event, club, sport, hackathon, festival… |
| Overall | overall, recommend, satisfied, experience… |
