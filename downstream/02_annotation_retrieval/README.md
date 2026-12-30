# Annotation and similar-cell retrieval

Reference-based annotation, case reviews, and retrieval of similar cells (Figure 3).

Scripts:

- `compute_annotation.py`, `plot_annotation.py`: hierarchical F1 benchmark across six query datasets.
- `plot_audit.py`: case reviews for the Mellors and De Zuani datasets.
- `compute_query.py`, `plot_query.py`: retrieval of cells similar to the triple-positive fetal epithelial population.
- `knn.py`, `retrieval.py`: nearest-neighbor voting and retrieval.
- `lib/hierarchical_eval/`: hierarchical F1 implementation.

`results/` holds the annotation, case-review, and retrieval figures, and the metric tables.
