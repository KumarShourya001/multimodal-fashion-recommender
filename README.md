# Fashion Recommendation System

A multimodal fashion search and recommendation system built on the H&M Personalized Fashion Recommendations dataset. The core of the project is a **multimodal product search engine**: upload a clothing image or type a description in natural language, and retrieve visually and semantically similar products from a catalog of 71,000+ items.

> Note: This is an in-progress demo repository that includes both the initial (generic CLIP) and final (FashionCLIP) approaches to document the design journey. A cleaner, refactored version with a deployed interactive demo is planned.

---

## Overview

The system has two parts:

1. **Multimodal Search Engine (main focus)** — uses [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip) embeddings and a FAISS index to retrieve similar products. Because CLIP places images and text in a shared embedding space, the same index serves both:
   - **Image search** — upload a photo of a garment, get visually similar products.
   - **Text search** — type a query like *"black oversized t-shirt"* and get matching products.

2. **Purchase-Prediction Pipeline** — a separate component for the Kaggle benchmark that predicts the next items a customer will buy, using transaction-history signals.

---

## Design Journey: Why FashionCLIP

The project includes two embedding approaches because the first one revealed an important limitation, and the switch to the second is a core design decision worth documenting.

### Attempt 1 — Generic CLIP

The initial implementation used a generic CLIP model to embed product images. It worked end to end, but the retrieval quality was poor in a specific, diagnosable way:

- **Flat similarity scores.** Across very different garments, cosine similarities clustered in a narrow band (roughly 0.93–0.95). When everything is "equally similar," ranking becomes almost arbitrary.
- **Weak color and garment-type discrimination.** A purple hoodie query returned pink hoodies, olive cardigans, and unrelated items. A plain black t-shirt retrieved black dresses and blouses.

The root cause: generic CLIP is trained on broad internet images, so "clothing on a white background" collapses into one dense region of its embedding space. It does not spread fashion items apart enough to separate them by type or color.

### Attempt 2 — FashionCLIP

Switching to **FashionCLIP** (a CLIP variant fine-tuned on fashion product data) directly addressed this:

- Embeddings became far more discriminative — similar items retrieved are genuinely the same garment type and color family.
- The same shared image/text space enabled reliable **text-to-image** search ("black oversized t-shirt" returns matching products).

The pipeline (FAISS index, search logic, deployment) stayed identical; only the encoder changed. This isolated the embedding model as the real quality bottleneck.

### Challenges Faced

- **Embedding regeneration.** FashionCLIP lives in a different embedding space, so all 71K image embeddings had to be re-encoded from scratch.
- **Long GPU encoding under constraints.** Encoding 71K images on free Colab meant frequent session resets, Google Drive read throttling, RAM-driven DataLoader crashes, and GPU usage limits. Solved with batched inference, mixed-precision, and **checkpointing** so runs could resume after interruptions.
- **Transformers API quirk.** In the installed version, `get_image_features` returned a pooled-output object rather than the projected embedding. Using `vision_model` + `visual_projection` explicitly was required to get the correct 512-dim CLIP-space vectors (not the pre-projection 768-dim vision features).
- **Query/database preprocessing must match.** Color-boosting or background-dampening the query image alone pushed it away from the unmodified database embeddings and hurt results — a reminder that query and index must be encoded identically.

### Documented Limitation

Even with FashionCLIP, plain dark garments on white backgrounds remain somewhat ambiguous (a flat black tee and a flat black dress look similar with no body to show drape). This is a fundamental limit of image-only similarity and motivates combining visual similarity with text/metadata signals.

---

## Purchase Prediction (Kaggle benchmark)

A lightweight candidate-generation pipeline over 15M+ transactions, evaluated with MAP@12 on the Kaggle H&M benchmark (1.37M customers). For each customer, predictions are assembled from:

1. **Recency-weighted repurchase** — items the customer bought, weighted by how recently and how often (the strongest signal in this dataset).
2. **Item co-occurrence** — items frequently bought alongside a customer's recent purchases.
3. **Visual similarity** — FashionCLIP nearest neighbors of recently purchased items.
4. **Popularity** — recent best-sellers as a fallback.

This reached a MAP@12 of ~0.021, roughly double a popularity-only baseline. The notebooks document the iterative improvements (baseline -> weighted repurchase -> co-occurrence) and the reasoning behind each. Notably, per-customer embedding retrieval was tested and found to add little over transaction-based signals, so it was replaced with faster precomputed lookups — an example of choosing the approach that actually works over the more complex one.

---

## Repository Structure

```
fashion-recommendation-system/
├── notebooks/
│   ├── 01_data_filtering.ipynb       # Filters and syncs articles, transactions, and images
│   ├── 02_embeddings_clip.ipynb      # Initial generic CLIP embeddings (first approach)
│   ├── 03_embeddings_fashionclip.ipynb # FashionCLIP embeddings (final approach)
│   ├── 04_search.ipynb               # Builds FAISS index; image + text search
│   └── 05_kaggle_submission.ipynb    # Purchase-prediction submission
└── src/
    ├── paths.py
    ├── utils.py
    └── model_loader.py
```

---

## Tech Stack

- **Models / ML:** CLIP, FashionCLIP (Hugging Face Transformers, PyTorch), FAISS vector search
- **Data:** Pandas, NumPy (15M+ transactions, 71K+ products)
- **Environment:** Google Colab (GPU)

---

## Dataset

[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) — ~25 GB, including product images, article metadata, and transaction history. Only articles with available images (71,664) were used for the embedding-based search.

---

## Notes

This is a personal learning project. The search component is the main contribution; the purchase-prediction pipeline is a baseline built to engage with the original Kaggle task. Both CLIP and FashionCLIP notebooks are kept to document the design decision behind the final approach.
