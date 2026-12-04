# Legal Intelligence System — Hybrid Retrieval for Indian Legal Documents

A research prototype for retrieving relevant Indian legal case documents from long, unstructured legal queries. The notebook combines lexical retrieval, transformer-based dense retrieval, query processing, and retrieval evaluation.

> **Scope and limitations:** This is an academic/research prototype, not a deployed legal product and not a substitute for legal research or professional legal advice. The repository does not claim that external clients or members of the public used the system. Dataset files are not redistributed here; follow the dataset provider's terms and download instructions.

## What it does

Given a legal query, the pipeline:
1. Loads AILA-style queries, case documents, and relevance judgments.
2. Splits long case documents into overlapping token chunks.
3. Builds a BM25 lexical index over chunks.
4. Encodes chunks with `law-ai/InLegalBERT` and creates a dense vector index.
5. Retrieves candidates from both BM25 and dense search, then combines scores to rank case documents.
6. Evaluates retrieval using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
7. Explores triplet-loss fine-tuning of InLegalBERT and compares the baseline embedding model with E5-Large.

## Architecture

![Legal retrieval architecture](images/architecture.png)

## Repository structure

```text
legal-intelligence-system/
├── notebooks/
│   └── legal_ai_research.ipynb   # Original end-to-end notebook
├── images/
│   ├── architecture.png
│   └── evaluation_summary.png
├── docs/
│   └── EXPERIMENT_NOTES.md
├── results/
│   └── reported_metrics.csv
├── src/
│   └── README.md                 # Notes on extracting reusable modules
├── requirements.txt
├── .gitignore
└── README.md
```

## Models and methods

| Component | Implementation in notebook |
|---|---|
| Long-query handling | BART (`facebook/bart-large-cnn`) summarization for long inputs |
| Legal-domain encoder | InLegalBERT (`law-ai/InLegalBERT`) |
| Lexical retrieval | BM25 (`rank_bm25`) |
| Dense retrieval | Mean-pooled transformer embeddings with cosine/dot-product search |
| Hybrid ranking | Weighted score: 0.6 × normalized BM25 + 0.4 × dense score |
| Fine-tuning experiment | TripletMarginLoss with query/positive/negative examples |
| Alternative encoder | E5-Large (`intfloat/e5-large-v2`) |

The notebook uses a simple NumPy vector index for dense search. `faiss-cpu` is installed in the notebook environment but the displayed retrieval path uses the custom NumPy index.

## Dataset

The notebook downloads the dataset through KaggleHub:

```python
import kagglehub
path = kagglehub.dataset_download("ananyapam7/legalai")
```

The loader expects these files/folders under the downloaded dataset directory:

- `Query_doc.txt`
- `Object_casedocs/`
- `relevance_judgments_priorcases.txt`
- `relevance_judgments_statutes.txt`

Check the Kaggle dataset page and its license/terms before downloading or using the data. Do not commit the raw legal corpus or any restricted material to this repository.

## Run the notebook

The notebook was developed in a Kaggle-style GPU environment. A CUDA-enabled GPU is strongly recommended, especially for embedding tens of thousands of chunks and loading E5-Large.

### 1. Clone and install

```bash
git clone https://github.com/YOUR-USERNAME/legal-intelligence-system.git
cd legal-intelligence-system
pip install -r requirements.txt
```

### 2. Open the notebook

Open `notebooks/legal_ai_research.ipynb` in Kaggle, Google Colab, or Jupyter. If using Kaggle, enable internet access and GPU where available. If using Colab, install dependencies in the first cell and ensure KaggleHub can access the dataset.

### 3. Run in order

Run cells from top to bottom. Model downloads and embedding generation can take substantial time and disk/GPU memory. The E5-Large comparison is a separate, resource-intensive experiment.

## Evaluation results recorded in the notebook

The notebook reports the following full-set baseline evaluation over 50 queries:

| Metric | Reported value |
|---|---:|
| Mean Precision@1 | 0.1000 |
| Mean Precision@3 | 0.0333 |
| Mean Precision@5 | 0.0280 |
| Mean Precision@10 | 0.0280 |
| Mean Precision@20 | 0.0170 |
| Mean Precision@50 | 0.0084 |
| Mean Precision@100 | 0.0064 |
| Mean Reciprocal Rank | **0.1290** |
| Queries with at least one match in top 100 | 23 / 50 |

A separate model-comparison cell reports results on the 10 held-out queries (AILA_Q41–AILA_Q50):

| Embedding model | Mean P@5 | Mean MRR |
|---|---:|---:|
| InLegalBERT baseline | 0.040 | 0.145 |
| E5-Large | 0.040 | 0.138 |

**Interpretation:** E5-Large did not improve the reported held-out retrieval metrics over InLegalBERT in this experiment. This is a useful negative result: domain-specific representations appeared more suitable for this Indian legal retrieval task than the tested general retrieval encoder. The full 50-query MRR (0.129) and the separate 10-query comparison MRR (0.145 / 0.138) are different evaluation slices and should not be conflated.

## What I would improve next

- Tune chunk size/stride and the BM25/dense score weight using a validation split.
- Use attention-mask-aware mean pooling consistently (the original notebook contains both masked and unmasked pooling variants).
- Add a stronger reranker and evaluate it on a held-out query set.
- Improve negative sampling for triplet training with hard negatives.
- Add reproducible seeds, a config file, experiment tracking, and automated tests for ranking metrics.
- Separate case retrieval and statute retrieval into clearly evaluated pipelines.
- Add a lightweight API/UI only after retrieval quality and citation traceability are validated.

## Reproducibility and responsible use

- Results above are transcribed from the uploaded notebook outputs; reruns may differ with package versions, hardware, dataset revisions, or random seeds.
- The notebook contains exploratory cells and environment-specific paths (including Kaggle paths). Review these before running outside Kaggle.
- Do not use retrieved passages as authoritative legal advice. Verify source documents, citations, jurisdiction, and current legal status independently.

## Author

**Harina Malhotra**  
[LinkedIn](https://www.linkedin.com/in/harina-malhotra-705438287) · [GitHub](https://github.com/harinamalhotra)
