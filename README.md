<h1 align="center">Vietnamese Medical Named Entity Recognition</h1>

<p align="center">
  A PhoBERT-based NER model fine-tuned to identify 18 medical entity types in Vietnamese clinical text.
</p>

<p align="center">
  <a href="#data">Data</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#entity-types">Entity Types</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

---

## Repository Structure

```text
.
├── tokenizer/                # Saved PhoBERT tokenizer
├── config.yaml               # Model hyperparameters and label mappings
├── viemedner-phobert.ipynb   # Training notebook
├── inference.py              # ONNX Runtime inference pipeline
├── export_model.py           # PyTorch → ONNX export script
├── performance.png           # Per-class precision / recall / F1 chart
└── requirements.txt          # Python dependencies
```

---

## Data

The model is trained on the [**🤗VietMed-NER**](https://huggingface.co/datasets/leduckhai/VietMed-NER) dataset, a Vietnamese medical NER benchmark derived from clinical speech transcripts.

```python
from datasets import load_dataset
dataset = load_dataset('leduckhai/VietMed-NER')
```

| Split | Usage |
| --- | --- |
| `train` | Fine-tuning |
| `validation` | Model checkpointing |
| `test` | Final evaluation |

Text is **word-segmented** with [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP) (`wseg` annotator) before tokenization, which handles multi-syllable Vietnamese compound words (e.g. `Bệnh nhân` → `Bệnh_nhân`).

---

## Architecture

```text
Vietnamese clinical text
        │
        ▼
VnCoreNLP word segmenter (wseg)
        │  segmented words
        ▼
PhoBERT tokenizer  (BPE, max_length = 35)
        │  token IDs + attention mask
        ▼
┌──────────────────────────────────────┐
│  PhoBERT-base  (vinai/phobert-base)  │
│  12-layer Transformer encoder        │
└──────────────────────────────────────┘
        │  last_hidden_state  [B, L, 768]
        ▼
Dropout(0.3) → Linear(768 → 37)
        │  logits  [B, 37, L]
        ▼
argmax → BIO label sequence → entity spans
```

| Setting | Value |
| --- | --- |
| Backbone | `vinai/phobert-base` |
| Hidden size | 768 |
| Number of classes | 37 (BIO tags) |
| Max sequence length | 35 tokens |
| Dropout | 0.3 |
| Optimizer | Adam (encoder lr: 5e-5, head lr: 5e-4) |
| Loss | CrossEntropyLoss with inverse-frequency class weights |

---

## Entity Types

The model recognises **18 medical entity categories** using BIO tagging (37 tags total):

| Entity | Description | Example |
| --- | --- | --- |
| `DISEASESYMTOM` | Disease names and symptoms | *đau gắt vùng thượng vị* |
| `DRUGCHEMICAL` | Drug and chemical names | *Omeprazole 20mg* |
| `TREATMENT` | Treatment procedures | *dùng* |
| `DIAGNOSTICS` | Diagnostic procedures | *chụp CT ổ bụng* |
| `MEDDEVICETECHNIQUE` | Medical devices / techniques | *CT* |
| `ORGAN` | Anatomical organs and body parts | *ổ bụng* |
| `SURGERY` | Surgical procedures | *phẫu thuật* |
| `PERSONALCARE` | Personal care activities | — |
| `PREVENTIVEMED` | Preventive medicine | *chỉ định* |
| `FOODDRINK` | Food and drink | *hải sản* |
| `UNITCALIBRATOR` | Measurement units and values | *20mg* |
| `DATETIME` | Date and time expressions | *tối qua* |
| `AGE` | Age expressions | *45 tuổi* |
| `GENDER` | Gender references | *nam* |
| `OCCUPATION` | Occupations / patient roles | *Bệnh nhân* |
| `ORGANIZATION` | Medical organizations | *Chợ Rẫy* |
| `LOCATION` | Geographic locations | *Bệnh viện* |
| `TRANSPORTATION` | Transportation references | — |

---

## Results

Per-class **Precision**, **Recall**, and **F1-score** on test set:

<p align="center">
  <img src="performance.png" alt="Per-class model performance analysis" width="800">
</p>

Top-performing classes (F1 ≥ 0.90): `OCCUPATION`, `GENDER`, `AGE`, `DATETIME`, `DISEASESYMTOM`, `LOCATION`.

---
