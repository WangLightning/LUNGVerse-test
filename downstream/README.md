# Downstream analyses

Analysis code and results for the downstream sections of the paper.

| Directory | Figures | What it does |
| --- | --- | --- |
| `01_integration_benchmark` | 2 | scIB metrics and UMAPs for the healthy and disease cohorts |
| `02_annotation_retrieval` | 3 | Hierarchical F1, similarity-weighted neighbors, and similar-cell retrieval |
| `03_fetal_development` | 4 | Fetal atlas, epithelial pseudotime, fate bias, and gene networks |
| `04_multi_disease_atlas` | 5–6 | Disease atlas, sample distances, gene attribution, and epithelial states |

`requirements.txt` lists the packages these scripts import.

## Results

Each module's `results/` directory holds the figures (PNG) and summary tables (CSV) for the paper.

Gene embeddings are read with `GeneEmbeddingStore` from `lungverse`. Gene attribution uses `lungverse.modeling.LUNGVerseEncoder` from `04_multi_disease_atlas/attribution.py`.
