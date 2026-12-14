# AI-Generated Text Detection & Model Attribution

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square) ![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat-square) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square)

> نظام من مرحلتين: هل النص مكتوب بواسطة إنسان أم ذكاء اصطناعي؟ وإذا كان آلياً، فأي نموذج كتبه؟

A two-stage system for **machine-generated text detection**:

1. **Stage 1, Human vs AI:** was this text written by a person or by an LLM?
2. **Stage 2, Attribution:** if an LLM wrote it, which family or model? (open-source vs closed models, and GPT-4 vs GPT-3 vs Mistral-7B-Chat)

The project compares classical TF-IDF models with a fine-tuned **DistilBERT that uses a chunking strategy** for long documents.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hamza123dwai/ai-text-detection-and-attribution/blob/main/notebooks/02_stage1_human_vs_ai.ipynb)

## Results

**Stage 1: Human vs AI** (5,588 test texts)

| Model | Accuracy | F1 (weighted) | ROC-AUC |
|---|---:|---:|---:|
| **DistilBERT + chunking** | **0.988** | **0.988** | **0.999** |
| Random Forest | 0.981 | 0.981 | 0.999 |
| Linear SVM | 0.978 | 0.978 | 0.996 |
| Voting Ensemble | 0.944 | 0.945 | 0.994 |
| Logistic Regression | 0.938 | 0.940 | 0.976 |
| XGBoost | 0.915 | 0.917 | 0.956 |

**Stage 2a: Open-source vs closed LLMs** (Llama, Mistral, Qwen, Gemma, MPT vs GPT-4o, GPT-4, GPT-3.5, Cohere). Best: DistilBERT + chunking, **0.96 accuracy**.

**Stage 2b: Model attribution, GPT-4 vs GPT-3 vs Mistral-7B-Chat.** Best: **0.977 accuracy**, macro F1 ≈ 0.97.

![Stage 1 comparison](assets/stage1_model_comparison.png)

## What makes it interesting

- **Dataset engineering:** builds a balanced corpus from **RAID** (ACL 2024 benchmark, 11 generators) and **Defactify4** (NYT articles plus LLM rewrites). Only clean RAID samples are kept (`attack == none`, `decoding == greedy`), and wide tables are reshaped to long format.
- **Chunking for long texts:** each document is split into 512-token chunks with an overlap of 50. Each chunk is classified, and the chunk probabilities are averaged.
- **Catching source leakage:** an early attribution experiment reached 99.89% accuracy. That was too good to be true: the model was learning which *dataset* a text came from, not the *writing style*. The final attribution task uses only texts from a single source (RAID), which gives the more realistic 97.7%.
- Hybrid features: TF-IDF n-grams plus stylometric numeric features, with SMOTE for class balance.

## Pipeline

```text
RAID + Defactify4 ─► 01 build dataset ─► 02 Stage 1: Human vs AI ─┐
                                        03 Stage 2: Open vs Closed ├─► 04 Gradio app (full system)
                                        04 Stage 2: GPT-4/GPT-3/Mistral ┘
```

## Repository structure

```text
notebooks/
├── 01_build_dataset.ipynb
├── 02_stage1_human_vs_ai.ipynb
├── 03_stage2_open_vs_closed_ai.ipynb
└── 04_model_attribution_and_gradio_app.ipynb
```

## Data

- [RAID](https://huggingface.co/datasets/liamdugan/raid): `liamdugan/raid`
- [Defactify4](https://huggingface.co/datasets/gsingh1-py/train): `gsingh1-py/train`

## How to run

The notebooks were developed on **Google Colab** (GPU runtime recommended).

1. Open a notebook with the Colab badge above, or clone the repo:
   ```bash
   git clone https://github.com/Hamza123dwai/ai-text-detection-and-attribution.git
   cd ai-text-detection-and-attribution
   pip install -r requirements.txt
   ```
2. In Colab choose **Runtime → Change runtime type → GPU**.
3. Update the Google Drive paths at the top of each notebook (`/content/drive/MyDrive/...`) to where you keep the data.
4. Run the cells from top to bottom.

> Datasets and trained weights are not stored in this repository because of their size. Each notebook downloads or loads them as described in the **Data** section.
