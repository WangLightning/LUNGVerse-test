# LUNGVerse-v1.0

Cell embedding model for human lung single-cell RNA-seq.

- Architecture: 4-layer Transformer encoder, hidden size 128, 4 attention heads, maximum length 2048 tokens
- Vocabulary: 25,424 human Ensembl genes
- Output: a 128-dimensional, L2-normalized cell embedding, scaled by 10
