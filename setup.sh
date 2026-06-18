#!/bin/bash
# ================================================================
#  OptiASAR — One-shot Mac M1 Setup & Launch Script
#  Usage:  bash setup.sh
# ================================================================
set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

echo -e "\n${GREEN}═══════════════════════════════════════════════${NC}"
echo -e "${GREEN}  OptiASAR — Mac M1/M2 Setup${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════${NC}\n"

# ── Python check ─────────────────────────────────────────────────
PY=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "${YELLOW}[1/6] Python version: $PY${NC}"

# ── Virtual environment ───────────────────────────────────────────
if [ ! -d ".venv" ]; then
  echo -e "${YELLOW}[2/6] Creating virtual environment...${NC}"
  python3 -m venv .venv
else
  echo -e "${YELLOW}[2/6] Virtual environment already exists.${NC}"
fi

source .venv/bin/activate
echo "      Activated: $(which python)"

# ── Pip upgrade ───────────────────────────────────────────────────
pip install --upgrade pip --quiet

# ── TensorFlow for Apple Silicon ─────────────────────────────────
echo -e "${YELLOW}[3/6] Installing TensorFlow for Apple Silicon...${NC}"
pip install tensorflow-macos==2.13.0 --quiet
pip install tensorflow-metal==1.0.1 --quiet

# ── PyTorch for Mac ───────────────────────────────────────────────
echo -e "${YELLOW}[4/6] Installing PyTorch (Apple Silicon)...${NC}"
pip install torch torchvision torchaudio --quiet

# ── Other dependencies ────────────────────────────────────────────
echo -e "${YELLOW}[5/6] Installing remaining dependencies...${NC}"
pip install \
  transformers==4.35.0 huggingface-hub \
  nltk==3.8.1 spacy==3.7.2 \
  pandas==2.1.0 numpy==1.24.3 scikit-learn==1.3.0 \
  matplotlib==3.7.2 seaborn==0.12.2 \
  fastapi==0.104.1 "uvicorn[standard]==0.24.0" python-multipart==0.0.6 \
  joblib==1.3.2 --quiet

# ── spaCy model ───────────────────────────────────────────────────
python -m spacy download en_core_web_sm --quiet

echo -e "\n${GREEN}[6/6] Setup complete!${NC}"
echo -e "\n${GREEN}Next steps:${NC}"
echo -e "  ${YELLOW}1. Activate environment:${NC}  source .venv/bin/activate"
echo -e "  ${YELLOW}2. Train the model:${NC}        python train.py --csv data/collegereview2023.csv"
echo -e "  ${YELLOW}3. Start the API:${NC}          python api.py"
echo -e "  ${YELLOW}4. Open browser:${NC}           http://localhost:8000\n"
