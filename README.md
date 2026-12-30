# LUNGVerse

LUNGVerse is a foundation model for human lung single-cell RNA-seq. It maps raw gene counts to a 128-dimensional cell embedding that is shared across studies, so new datasets can be compared with existing ones without fine-tuning or batch labels.

![Figure 1. LUNGVerse pretraining on LUNGCorpus, model architecture, and applications in lung biology.](docs/figures/figure1.png)

This release includes the pretrained model, inference tools, a lung integration tutorial, and downstream analysis scripts.

## Overview

- **Pretraining data.** LUNGCorpus, 10.06 million human lung cells from 1,696 donors across 88 datasets. It covers fetal lung, healthy adult lung, and 25 pulmonary conditions.
- **Architecture.** A 4-layer bidirectional Transformer encoder (hidden size 128, 4 attention heads, maximum length 2,048 tokens). Each cell is encoded as a rank-ordered list of expressed genes.
- **Objectives.** Masked gene prediction, Cell Ontology-guided learning (cell-type prototypes and ontology relational alignment), and donor-aware minibatch sampling.
- **Output.** A 128-dimensional cell embedding. Each vector is L2-normalized and then multiplied by 10 (`tau` = 0.01), so its L2 norm is 10. The model also returns contextual gene embeddings from the final Transformer layer.

LUNGVerse is applied to:

- Integration of lung datasets across studies (scIB benchmark on held-out healthy and multi-disease cohorts).
- Reference-based cell annotation and label-free retrieval of similar cells.
- Fetal lung developmental trajectories and epithelial fate bias.
- A multi-disease cell atlas and sample atlas, including transitional and aberrant epithelial states.

## Installation

Requires Python 3.11. This install includes plotting and Jupyter.

1. Clone this repository or choose **Code → Download ZIP** on GitHub and extract the archive. Open a terminal in the directory containing `environment.yml` and run the following commands.

   ```bash
   conda env create -f environment.yml
   conda activate lungverse
   ```

2. Install a PyTorch build that matches your CUDA driver. The package requires `torch>=2.4`. The paper results were produced with `torch==2.8.0` and CUDA 12.8:

   ```bash
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   ```

   For CUDA 12.1 or 12.2, use:

   ```bash
   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
   ```

   For other drivers, choose the command at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

3. Install LUNGVerse:

   ```bash
   pip install -e .
   ```

## Download weights and demo data

On this repository’s GitHub page, open **Releases**, select **v1.0.1**, and expand **Assets**.

- Download `LUNGVerse-v1.0.1-weights.zip` for inference on your own data.
- For the quick start and tutorial, also download `LUNGVerse-v1.0.1-demo.zip`.

Extract both archives into the repository root. The files should be arranged as follows.

```
LUNGVerse/
├── weights/LUNGVerse-v1.0/          config.json, pytorch_model.bin, vocab/
└── demo_data/lung_integration/      adata.h5ad, reference/
```

## Quick start

```python
import scanpy as sc
from lungverse import LUNGVerse

model = LUNGVerse.from_pretrained("weights/LUNGVerse-v1.0")
adata = sc.read_h5ad("demo_data/lung_integration/adata.h5ad")
model.check(adata)
model.embed(adata)                       # writes adata.obsm["X_lungverse"]
model.umap(adata, color=["celltype_coarse", "dataset"])
```

Input requirements:

- Raw counts in `X`, or a counts layer selected with `layer=`.
- Human Ensembl gene IDs in `var_names`. Gene symbols are converted automatically.
- `model.check(adata)` reports how many genes match the vocabulary before embedding.

The default batch size is 32. If GPU memory runs out, the batch size is halved automatically.

To embed each gene token of each cell, use `model.embed_genes(adata, out_dir)`. Read the output with `GeneEmbeddingStore`.

## Command line

```bash
lungverse check --input in.h5ad --weights weights/LUNGVerse-v1.0
lungverse embed --input in.h5ad --weights weights/LUNGVerse-v1.0 --output out.h5ad
```

Optional flags: `--gene-col`, `--layer`, `--device`, `--batch-size`. `embed` will not overwrite an existing output unless `--overwrite` is set.

## Tutorial

`tutorials/tutorial_lung_integration.ipynb` runs the demo end to end: checking the input, computing embeddings, and plotting UMAPs. From the repository root:

```bash
jupyter notebook tutorials/tutorial_lung_integration.ipynb
```

Results are shown in the notebook and are not written to disk.

## Downstream analysis

`downstream/` contains the analysis code for the paper's downstream results (Figures 2–6), along with the result figures and tables. See [`downstream/README.md`](downstream/README.md).

## Citation

The LUNGVerse preprint will be available soon. In the meantime, please cite the software version you used and include the GitHub release URL.

> LUNGVerse Team. LUNGVerse (v1.0.1). Computer software, 2026.

## License

The code and pretrained weights are available for noncommercial research under the [LUNGVerse Noncommercial Research License](LICENSE). Commercial use requires separate written permission. The demo data remain subject to the terms of the original datasets.

## Contact

For research inquiries, contact Linting Wang at [wanglinting@amss.ac.cn](mailto:wanglinting@amss.ac.cn). For bug reports, please open a GitHub issue.
