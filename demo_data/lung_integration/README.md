# Lung integration demo

This demo contains 20,000 cells sampled at random from the 158,687-cell normal-lung integration set. It illustrates how to embed cells from five studies in a shared space and compare the results with the supplied reference.

## Files

- `adata.h5ad` contains raw counts in `X`. Gene identifiers in `var_names` are human Ensembl IDs, and `var["gene_symbol"]` contains the corresponding gene symbols. The observation columns are `dataset`, `donor`, `sample`, `celltype_coarse`, and `celltype_mapped`.
- `reference/X_lungverse.npy` contains the 20,000 x 128 reference embeddings computed with LUNGVerse v1.0. The rows follow the cell order in `adata.h5ad`.

## Data sources

| Study | Label in `obs["dataset"]` | Cells | Source data |
| --- | --- | ---: | --- |
| [Hu et al., 2024](https://pubmed.ncbi.nlm.nih.gov/39147413/) | `Hu_2024` | 4,300 | [GEO GSE222374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE222374) |
| [Wells et al., 2025](https://doi.org/10.1038/s41590-025-02241-4) | `Wells_2025` | 6,248 | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/cc431242-35ea-41e1-a100-41e0dec2665b) |
| [Wong et al., 2024](https://doi.org/10.1016/j.ajt.2024.08.019) | `Wong_2024` | 6,331 | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/9f29fcd0-7075-4420-bd61-e2ec1aebad89) |
| [De Zuani et al., 2024](https://doi.org/10.1038/s41467-024-48700-8) | `Zuani_2024` | 544 | [ArrayExpress E-MTAB-13526](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-13526) |
| [Mellors et al., 2025](https://pubmed.ncbi.nlm.nih.gov/40232854/) | `Mellors_2025` | 2,577 | [GEO GSE290834](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290834) |

We selected lung cells, harmonized gene identifiers and cell-type annotations across studies, and combined the sampled cells into one AnnData object. The reference embeddings were generated for this demo.

## Attribution and reuse

Please cite the original studies when reusing these data. The LUNGVerse Noncommercial Research License excludes the demo data. The original data providers' terms apply.

The Wells and Wong datasets were obtained through [CELLxGENE Discover](https://cellxgene.cziscience.com/docs/032__Contribute%20and%20Publish%20Data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing or adapting these data, credit the original contributors, link to the license, and indicate any changes.

For the Hu and Mellors datasets, see the [GEO data policy](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html). For the De Zuani dataset, see the [EMBL-EBI terms of use](https://www.ebi.ac.uk/about/terms-of-use/).
