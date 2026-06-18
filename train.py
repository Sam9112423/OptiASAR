"""
OptiASAR — Training Script
Adapted from OptiASAR_College_Reviews.ipynb for local Mac M1 execution.

Usage:
    python train.py --csv data/collegereview2023.csv
"""

import os
import sys
import argparse
import re
import time
import json
import warnings
import joblib
from collections import defaultdict

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Argument Parsing ─────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train OptiASAR model")
parser.add_argument("--csv",     default="data/collegereview2023.csv", help="Path to CSV dataset")
parser.add_argument("--epochs",  type=int, default=30,   help="Max training epochs")
parser.add_argument("--batch",   type=int, default=32,   help="Batch size")
args = parser.parse_args()

CSV_PATH   = args.csv
EPOCHS     = args.epochs
BATCH_SIZE = args.batch

# ── Imports ──────────────────────────────────────────────────────────────────
print("=" * 60)
print("  OptiASAR — Aspect-Based Sentiment Analysis (Training)")
print("=" * 60)

print("\n[1/8] Importing libraries...")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless for terminal
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
import spacy

from transformers import AutoTokenizer, AutoModel
import torch

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.text import Tokenizer as KerasTokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import (
    Input, Embedding, SpatialDropout1D, Bidirectional,
    LSTM, GRU, Dense, Dropout, Flatten, Concatenate,
    RepeatVector, BatchNormalization, GlobalAveragePooling1D,
    MultiHeadAttention
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ── NLTK Downloads ────────────────────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "punkt", "averaged_perceptron_tagger",
            "punkt_tab", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

print(f"   TensorFlow : {tf.__version__}")
print(f"   PyTorch    : {torch.__version__}")
print(f"   Device     : {'MPS (Apple Silicon)' if torch.backends.mps.is_available() else 'CPU'}")

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATASET
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[2/8] Loading dataset from: {CSV_PATH}")

df = None
for enc in ['utf-8', 'latin-1', 'cp1252']:
    try:
        df = pd.read_csv(CSV_PATH, encoding=enc, engine='python', on_bad_lines='skip')
        print(f'   Loaded with encoding: {enc}')
        break
    except Exception as e:
        print(f'   Tried {enc}: {e}')

if df is None:
    print('   ERROR: Could not load CSV. Please check the file path.')
    sys.exit(1)

# Clean up
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

df = df.dropna(subset=["review", "rating"]).reset_index(drop=True)
df["review"]  = df["review"].astype(str)
df["rating"]  = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset=["rating"]).reset_index(drop=True)

print(f"   Dataset shape : {df.shape}")
print(f"   Columns       : {list(df.columns)}")
print(f"   Rating range  : {df['rating'].min():.1f} – {df['rating'].max():.1f}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — SENTIMENT LABELS
# ═══════════════════════════════════════════════════════════════════════════════
def rating_to_sentiment(r):
    if r >= 8.0:  return "Positive"
    elif r >= 6.0: return "Neutral"
    else:          return "Negative"

df["sentiment"]     = df["rating"].apply(rating_to_sentiment)
df["review_length"] = df["review"].apply(lambda x: len(x.split()))

print("\n   Sentiment distribution:")
print(df["sentiment"].value_counts().to_string())

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/8] Preprocessing reviews...")

nlp_spacy  = spacy.load("en_core_web_sm")
lemmatizer = WordNetLemmatizer()
STOPWORDS  = set(stopwords.words("english"))
KEEP_WORDS = {"no", "not", "very", "most", "more", "less", "too", "but"}
STOPWORDS  = STOPWORDS - KEEP_WORDS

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

df["clean_review"] = df["review"].apply(preprocess_review)
print("   Preprocessing complete.")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — ASPECT EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4/8] Extracting aspects...")

ASPECT_KEYWORDS = {
    "academics":   ["professor", "faculty", "teacher", "subject", "course", "curriculum",
                    "lecture", "knowledge", "teaching", "study", "syllabus", "exam",
                    "education", "learning", "class", "mentor", "instructor"],
    "placement":   ["placement", "company", "job", "salary", "package", "recruit",
                    "career", "hire", "lpa", "internship", "campus", "offer",
                    "mnc", "tcs", "wipro", "infosys", "industry", "employ"],
    "campus":      ["campus", "infrastructure", "lab", "library", "hostel", "canteen",
                    "facility", "ground", "building", "equipment", "transport",
                    "wifi", "internet", "cafeteria", "garden", "clean"],
    "fees":        ["fee", "cost", "affordable", "scholarship", "expensive", "tuition",
                    "fund", "financial", "cheap", "worth", "money", "price",
                    "stipend", "loan", "concession"],
    "student_life":["event", "club", "sport", "culture", "activity", "festival",
                    "competition", "hackathon", "social", "friend", "community",
                    "life", "fun", "programme", "workshop", "seminar"],
    "overall":     ["overall", "experience", "recommend", "satisfied", "good", "great",
                    "excellent", "amazing", "best", "worst", "average", "bad",
                    "disappointed", "happy", "proud"]
}

ALL_ASPECTS = list(ASPECT_KEYWORDS.keys())
ASPECT2ID   = {a: i for i, a in enumerate(ALL_ASPECTS)}
ID2ASPECT   = {i: a for a, i in ASPECT2ID.items()}

def extract_aspects(review_text):
    tokens   = set(word_tokenize(review_text.lower()))
    detected = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if tokens & set(keywords):
            detected.append(ASPECT2ID[aspect])
    if not detected:
        detected.append(ASPECT2ID["overall"])
    return detected

df["aspects"]            = df["clean_review"].apply(extract_aspects)
df["primary_aspect"]     = df["aspects"].apply(lambda x: x[0])
df["primary_aspect_name"]= df["primary_aspect"].apply(lambda x: ID2ASPECT[x])

print("   Aspect distribution:")
print(df["primary_aspect_name"].value_counts().to_string())

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — NER FEATURES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[5/8] Extracting NER features (may take a few minutes)...")
t0 = time.time()

NER_TYPES = ["ORG", "GPE", "PERSON", "PRODUCT", "FAC", "MONEY", "DATE", "LOC"]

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

ner_features = np.array([extract_ner_features(r) for r in df["review"]])
print(f"   NER extraction done in {time.time()-t0:.1f}s  |  shape: {ner_features.shape}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — BERT EMBEDDINGS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[6/8] Generating BERT embeddings (DistilBERT)...")

BERT_MODEL_NAME = "distilbert-base-uncased"
bert_tokenizer  = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
bert_model      = AutoModel.from_pretrained(BERT_MODEL_NAME)
bert_model.eval()

# Mac M1: use MPS if available, else CPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

bert_model = bert_model.to(device)
print(f"   BERT running on: {device}")

def get_bert_embeddings(texts, batch_size=32, max_len=128):
    all_embeddings = []
    n = len(texts)
    for start in range(0, n, batch_size):
        batch   = texts[start:start + batch_size]
        encoded = bert_tokenizer(batch, return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_len)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = bert_model(**encoded)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().float().numpy()
        all_embeddings.append(cls_emb)
        done = min(start + batch_size, n)
        if done % 500 == 0 or done == n:
            print(f"   Processed {done}/{n} reviews")
    return np.vstack(all_embeddings)

t0              = time.time()
bert_embeddings = get_bert_embeddings(df["review"].tolist())
print(f"   BERT embeddings shape : {bert_embeddings.shape}  |  {time.time()-t0:.1f}s")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — FEATURE ENGINEERING & SPLIT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[7/8] Feature engineering & train/val/test split...")

MAX_VOCAB   = 20000
MAX_SEQ_LEN = 200
EMBED_DIM   = 128

keras_tokenizer = KerasTokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
keras_tokenizer.fit_on_texts(df["clean_review"])

sequences = keras_tokenizer.texts_to_sequences(df["clean_review"])
X_text    = pad_sequences(sequences, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
X_aspect  = np.array(df["primary_aspect"]).reshape(-1, 1)

le = LabelEncoder()
y  = le.fit_transform(df["sentiment"])
NUM_CLASSES = len(le.classes_)
print(f"   Label mapping: {dict(zip(range(NUM_CLASSES), le.classes_))}")

X_aux = np.hstack([bert_embeddings, ner_features])     # N × (768+8)
AUX_DIM = X_aux.shape[1]

idx      = np.arange(len(df))
idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)
idx_val, idx_ts = train_test_split(idx_tmp, test_size=0.50, random_state=42, stratify=y[idx_tmp])

X_text_tr,  X_text_val,  X_text_ts  = X_text[idx_tr],   X_text[idx_val],   X_text[idx_ts]
X_asp_tr,   X_asp_val,   X_asp_ts   = X_aspect[idx_tr],  X_aspect[idx_val],  X_aspect[idx_ts]
X_aux_tr,   X_aux_val,   X_aux_ts   = X_aux[idx_tr],     X_aux[idx_val],     X_aux[idx_ts]
y_tr,       y_val,       y_ts        = y[idx_tr],         y[idx_val],         y[idx_ts]

print(f"   Train / Val / Test : {len(y_tr)} / {len(y_val)} / {len(y_ts)}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8 — MODEL DEFINITION & TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[8/8] Building & training OptiASAR model...")

VOCAB_SIZE   = min(MAX_VOCAB, len(keras_tokenizer.word_index)) + 1
N_ASPECTS    = len(ASPECT_KEYWORDS)
LSTM_UNITS   = 128
GRU_UNITS    = 64
DROPOUT_RATE = 0.3
L2_REG       = 1e-4
LEARNING_RATE= 1e-3

# ── Custom Multi-Head Self-Attention ─────────────────────────────────────────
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


# ── OptiASAR Model ────────────────────────────────────────────────────────────
def build_optiasar():
    inp_text   = Input(shape=(MAX_SEQ_LEN,), name="text_input")
    inp_aspect = Input(shape=(1,),           name="aspect_input")
    inp_aux    = Input(shape=(AUX_DIM,),     name="aux_input")

    emb_text   = Embedding(VOCAB_SIZE, EMBED_DIM, name="text_emb")(inp_text)
    emb_text   = SpatialDropout1D(DROPOUT_RATE)(emb_text)
    emb_aspect = Flatten()(Embedding(N_ASPECTS, 16, name="aspect_emb")(inp_aspect))
    emb_aspect = RepeatVector(MAX_SEQ_LEN)(emb_aspect)
    merged     = Concatenate(axis=-1)([emb_text, emb_aspect])

    # BiLSTM → GRU
    x = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True,
                           dropout=DROPOUT_RATE, recurrent_dropout=0.1,
                           kernel_regularizer=l2(L2_REG)), name="bilstm")(merged)
    x = BatchNormalization()(x)
    x = GRU(GRU_UNITS, return_sequences=True,
            dropout=DROPOUT_RATE, recurrent_dropout=0.1,
            kernel_regularizer=l2(L2_REG), name="gru")(x)

    # Multi-Head Self-Attention (Algorithm 3)
    x = MultiHeadSelfAttention(num_heads=4, head_dim=32, name="mhsa")(x)
    x = GlobalAveragePooling1D()(x)

    # BERT + NER auxiliary features
    aux = Dense(128, activation="relu")(inp_aux)
    aux = Dropout(DROPOUT_RATE)(aux)
    aux = Dense(64,  activation="relu")(aux)
    aux = Dropout(DROPOUT_RATE)(aux)

    combined = Concatenate()([x, aux])
    combined = Dense(128, activation="relu", kernel_regularizer=l2(L2_REG))(combined)
    combined = Dropout(DROPOUT_RATE)(combined)
    combined = Dense(64,  activation="relu", kernel_regularizer=l2(L2_REG))(combined)
    combined = Dropout(DROPOUT_RATE)(combined)
    out      = Dense(NUM_CLASSES, activation="softmax", name="output")(combined)

    model = Model(inputs=[inp_text, inp_aspect, inp_aux], outputs=out)
    model.compile(optimizer=Adam(LEARNING_RATE),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


optiasar_model = build_optiasar()
optiasar_model.summary()

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=8,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4,
                      min_lr=1e-6, verbose=1),
    ModelCheckpoint(os.path.join(MODELS_DIR, "best_optiasar.keras"),
                    monitor="val_accuracy", save_best_only=True, verbose=1),
]

print("\nTraining OptiASAR ...")
history = optiasar_model.fit(
    [X_text_tr, X_asp_tr, X_aux_tr], y_tr,
    validation_data=([X_text_val, X_asp_val, X_aux_val], y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluation ────────────────────────────────────────────────────────────────
print("\n─── Test Set Evaluation ───────────────────────────────────────")
y_pred = np.argmax(optiasar_model.predict([X_text_ts, X_asp_ts, X_aux_ts], verbose=0), axis=1)
print(classification_report(y_ts, y_pred, target_names=le.classes_))

# ── Save All Artifacts ────────────────────────────────────────────────────────
print("\nSaving model and artifacts...")

optiasar_model.save(os.path.join(MODELS_DIR, "optiasar_model.keras"))
joblib.dump(keras_tokenizer, os.path.join(MODELS_DIR, "keras_tokenizer.pkl"))
joblib.dump(le,              os.path.join(MODELS_DIR, "label_encoder.pkl"))

config = {
    "MAX_VOCAB":    MAX_VOCAB,
    "MAX_SEQ_LEN":  MAX_SEQ_LEN,
    "EMBED_DIM":    EMBED_DIM,
    "AUX_DIM":      AUX_DIM,
    "ASPECT2ID":    ASPECT2ID,
    "ID2ASPECT":    ID2ASPECT,
    "ASPECT_KEYWORDS": ASPECT_KEYWORDS,
    "NER_TYPES":    NER_TYPES,
    "NUM_CLASSES":  NUM_CLASSES,
    "BERT_MODEL":   BERT_MODEL_NAME,
}
with open(os.path.join(MODELS_DIR, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

print(f"\n✅  All artifacts saved to: {MODELS_DIR}/")
print("   - optiasar_model.keras")
print("   - keras_tokenizer.pkl")
print("   - label_encoder.pkl")
print("   - config.json")
print("\n   Run the API: python api.py")
print("=" * 60)
