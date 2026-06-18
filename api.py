"""
OptiASAR — FastAPI Backend
Loads the trained model and serves predictions via REST API.

Usage:
    python api.py
    # Then open http://localhost:8000
"""

import os
import re
import json
import joblib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import spacy
import torch
from transformers import AutoTokenizer, AutoModel
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
from tensorflow.keras.utils import custom_object_scope

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ── NLTK ─────────────────────────────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

# ── Custom Keras layer (must match train.py definition) ───────────────────────
class MultiHeadSelfAttention(tf.keras.layers.Layer):
    def __init__(self, num_heads=4, head_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.head_dim  = head_dim

    def build(self, input_shape):
        input_dim = input_shape[-1]
        glorot    = tf.keras.initializers.GlorotUniform()
        self.WQ = [self.add_weight(f"WQ_{i}", (input_dim, self.head_dim), initializer=glorot) for i in range(self.num_heads)]
        self.WK = [self.add_weight(f"WK_{i}", (input_dim, self.head_dim), initializer=glorot) for i in range(self.num_heads)]
        self.WV = [self.add_weight(f"WV_{i}", (input_dim, self.head_dim), initializer=glorot) for i in range(self.num_heads)]
        self.WO  = self.add_weight("WO", (self.num_heads * self.head_dim, input_dim), initializer=glorot)
        super().build(input_shape)

    def call(self, x):
        heads = []
        scale = tf.math.sqrt(tf.cast(self.head_dim, tf.float32))
        for i in range(self.num_heads):
            Q = tf.matmul(x, self.WQ[i])
            K = tf.matmul(x, self.WK[i])
            V = tf.matmul(x, self.WV[i])
            scores  = tf.matmul(Q, K, transpose_b=True) / scale
            weights = tf.nn.softmax(scores, axis=-1)
            heads.append(tf.matmul(weights, V))
        return tf.matmul(tf.concat(heads, axis=-1), self.WO)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_heads": self.num_heads, "head_dim": self.head_dim})
        return cfg

# ═══════════════════════════════════════════════════════════════════════════════
# Load all artifacts at startup
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("  OptiASAR API — Loading model artifacts...")
print("=" * 55)

config_path = os.path.join(MODELS_DIR, "config.json")
if not os.path.exists(config_path):
    raise RuntimeError(
        "\n❌  Model not found. Run training first:\n"
        "       python train.py --csv data/collegereview2023.csv\n"
    )

with open(config_path) as f:
    CONFIG = json.load(f)

MAX_SEQ_LEN      = CONFIG["MAX_SEQ_LEN"]
ASPECT2ID        = CONFIG["ASPECT2ID"]
ID2ASPECT        = {int(k): v for k, v in CONFIG["ID2ASPECT"].items()}
ASPECT_KEYWORDS  = CONFIG["ASPECT_KEYWORDS"]
NER_TYPES        = CONFIG["NER_TYPES"]
BERT_MODEL_NAME  = CONFIG["BERT_MODEL"]

keras_tokenizer  = joblib.load(os.path.join(MODELS_DIR, "keras_tokenizer.pkl"))
le               = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

with custom_object_scope({"MultiHeadSelfAttention": MultiHeadSelfAttention}):
    optiasar_model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "optiasar_model.keras")
    )

print("   ✅  Keras model loaded")

# BERT
bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
bert_model_hf  = AutoModel.from_pretrained(BERT_MODEL_NAME)
bert_model_hf.eval()

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

bert_model_hf = bert_model_hf.to(device)
print(f"   ✅  DistilBERT loaded on: {device}")

nlp_spacy  = spacy.load("en_core_web_sm")
lemmatizer = WordNetLemmatizer()
STOPWORDS  = set(stopwords.words("english")) - {"no", "not", "very", "most", "more", "less", "too", "but"}

print("   ✅  spaCy + NLP utilities ready")
print("=" * 55)

# ═══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess_review(text):
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", "", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def get_bert_embedding(text):
    encoded = bert_tokenizer(
        [text], return_tensors="pt", padding=True,
        truncation=True, max_length=128
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = bert_model_hf(**encoded)
    return outputs.last_hidden_state[:, 0, :].cpu().float().numpy()


def extract_ner_features(text):
    vec = np.zeros(len(NER_TYPES), dtype=np.float32)
    doc = nlp_spacy(text[:512])
    for ent in doc.ents:
        if ent.label_ in NER_TYPES:
            vec[NER_TYPES.index(ent.label_)] += 1.0
    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def auto_detect_aspect(review_text):
    tokens = set(word_tokenize(review_text.lower()))
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if tokens & set(keywords):
            return aspect
    return "overall"


def predict(review_text: str, aspect_name: str = "auto") -> dict:
    if aspect_name == "auto":
        aspect_name = auto_detect_aspect(review_text)

    aspect_id = ASPECT2ID.get(aspect_name, ASPECT2ID["overall"])

    clean  = preprocess_review(review_text)
    seq    = keras_tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post")

    asp_arr  = np.array([[aspect_id]])
    bert_emb = get_bert_embedding(review_text)
    ner_feat = extract_ner_features(review_text).reshape(1, -1)
    aux      = np.hstack([bert_emb, ner_feat])

    probs     = optiasar_model.predict([padded, asp_arr, aux], verbose=0)[0]
    pred_cls  = int(np.argmax(probs))
    sentiment = le.inverse_transform([pred_cls])[0]

    return {
        "aspect":      aspect_name,
        "sentiment":   sentiment,
        "confidence":  round(float(probs[pred_cls]) * 100, 1),
        "probabilities": {
            cls: round(float(p) * 100, 1)
            for cls, p in zip(le.classes_, probs)
        },
        "detected_aspect": aspect_name,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI App
# ═══════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="OptiASAR API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
frontend_dir = os.path.join(BASE_DIR, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


class ReviewRequest(BaseModel):
    review: str
    aspect: str = "auto"   # auto | academics | placement | campus | fees | student_life | overall


@app.get("/")
def serve_frontend():
    index = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return {"message": "OptiASAR API is running. POST to /predict"}


@app.get("/health")
def health():
    return {"status": "ok", "model": "optiasar", "device": str(device)}


@app.get("/aspects")
def get_aspects():
    return {"aspects": ["auto"] + list(ASPECT_KEYWORDS.keys())}


@app.post("/predict")
def predict_endpoint(req: ReviewRequest):
    if not req.review.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty")
    try:
        result = predict(req.review, req.aspect)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(reviews: list[ReviewRequest]):
    if len(reviews) > 20:
        raise HTTPException(status_code=400, detail="Max 20 reviews per batch")
    return [predict(r.review, r.aspect) for r in reviews]


if __name__ == "__main__":
    import uvicorn
    print("\n🚀  OptiASAR API starting at http://localhost:8000")
    print("   Frontend  : http://localhost:8000")
    print("   API docs  : http://localhost:8000/docs\n")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
