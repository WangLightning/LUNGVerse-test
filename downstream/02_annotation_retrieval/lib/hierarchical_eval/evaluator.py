"""Hierarchical cell-type evaluation against the Cell Ontology.

Prediction and truth labels may be CL ids or cell-type names. They are resolved
to CL ids and scored on the ontology graph for exact F1, hierarchical F1,
LCA-F1, and HCM-F1.

Public functions:
    evaluate_cell_types: label sequences to a metric dictionary.
    evaluate_from_adata: AnnData plus a prediction table.
    evaluate_predictions: older wrapper around evaluate_cell_types.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import pandas as pd

from .hierarchical_metrics import OntologyEvaluationGraph
from .ontology_index import CellOntologyIndex, LabelResolver


def _metric_result_to_dict(metric, graph: OntologyEvaluationGraph) -> dict:
    meta = graph.metadata()
    return {
        "exact_macro_f1": metric.exact_macro_f1,
        "exact_micro_f1": metric.exact_micro_f1,
        "hierarchical_f": {
            "h_precision": metric.h_precision,
            "h_recall": metric.h_recall,
            "h_f1": metric.h_f1,
        },
        "flca": {
            "lca_precision": metric.lca_precision,
            "lca_recall": metric.lca_recall,
            "lca_f1": metric.lca_f1,
        },
        "hcf1": {
            "hcm_precision": metric.hcm_precision,
            "hcm_recall": metric.hcm_recall,
            "hcm_f1": metric.hcm_f1,
        },
        "n_total": metric.n_total,
        "n_evaluated": metric.n_evaluated,
        "n_unknown_pred": metric.n_unknown_pred,
        "n_true_oov": metric.n_true_oov,
        "evaluation_graph_summary": {
            "n_pred_clids": meta.n_pred_clids,
            "n_true_clids": meta.n_true_clids,
            "n_eval_nodes": meta.n_eval_nodes,
            "n_excluded_common_ancestors": meta.n_excluded_common_ancestors,
            "excluded_clids": meta.excluded_clids,
            "true_oov_count": meta.true_oov_count,
            "true_coverage": meta.true_coverage,
        },
    }


class CellTypeEvaluator:
    """Score predicted cell types on a Cell Ontology graph.

    owl_file is cl.owl. idmap_file maps a cell-type name to a label id.
    clid2labelid_file maps a CL id to that same label id.
    """

    def __init__(
        self,
        owl_file: Union[str, Path],
        idmap_file: Optional[Union[str, Path]] = None,
        clid2labelid_file: Optional[Union[str, Path]] = None,
    ) -> None:
        owl_path = Path(owl_file)
        if not owl_path.exists():
            raise FileNotFoundError(f"ontology file not found: {owl_path}")

        self._owl_file = str(owl_path)
        self._idmap_file = str(idmap_file) if idmap_file else None
        self._clid2labelid_file = str(clid2labelid_file) if clid2labelid_file else None

        base_index = CellOntologyIndex.from_owl(owl_path)
        self._index = base_index.with_idmap(idmap_file, clid2labelid_file)
        self._resolver = LabelResolver(self._index)

    @classmethod
    def from_owl(
        cls,
        owl_file: Union[str, Path],
        idmap_file: Optional[Union[str, Path]] = None,
        clid2labelid_file: Optional[Union[str, Path]] = None,
    ) -> "CellTypeEvaluator":
        return cls(owl_file, idmap_file, clid2labelid_file)

    def resolve(self, value: Any) -> Optional[str]:
        """Resolve one label to a CL id."""
        return self._resolver.resolve(value)

    def evaluate(
        self,
        pred_labels: Sequence[Any],
        true_labels: Sequence[Any],
        skip_unknown_pred: bool = False,
    ) -> dict:
        """Score one prediction column against one truth column."""
        pred_list = list(pred_labels)
        true_list = list(true_labels)
        if len(pred_list) != len(true_list):
            raise ValueError("pred_labels and true_labels have different lengths")

        pred_clids = self._resolver.resolve_batch(pred_list)
        true_clids = self._resolver.resolve_batch(true_list)
        graph = OntologyEvaluationGraph.from_index(
            self._index,
            pred_clids=pred_clids,
            true_clids=true_clids,
        )
        metric = graph.evaluate(skip_unknown_pred=skip_unknown_pred)
        return _metric_result_to_dict(metric, graph)


Evaluator = CellTypeEvaluator


def evaluate_cell_types(
    pred_labels: Sequence[Any],
    true_labels: Sequence[Any],
    owl_file: Union[str, Path],
    idmap_file: Optional[Union[str, Path]] = None,
    clid2labelid_file: Optional[Union[str, Path]] = None,
    skip_unknown_pred: bool = False,
) -> dict:
    """Score label sequences. Labels may be CL ids or cell-type names."""
    evaluator = CellTypeEvaluator(
        owl_file=owl_file,
        idmap_file=idmap_file,
        clid2labelid_file=clid2labelid_file,
    )
    return evaluator.evaluate(
        pred_labels=pred_labels,
        true_labels=true_labels,
        skip_unknown_pred=skip_unknown_pred,
    )


def evaluate_from_adata(
    adata,
    pred_df: pd.DataFrame,
    true_obs_key: str,
    owl_file: Union[str, Path],
    pred_label_key: str = "cl_id",
    idmap_file: Optional[Union[str, Path]] = None,
    clid2labelid_file: Optional[Union[str, Path]] = None,
    skip_unknown_pred: bool = False,
) -> dict:
    """Read truth from adata.obs and predictions from pred_df."""
    if true_obs_key not in adata.obs.columns:
        raise KeyError(f"adata.obs has no column {true_obs_key}")
    if pred_label_key not in pred_df.columns:
        raise KeyError(f"pred_df has no column {pred_label_key}")

    true_values = adata.obs[true_obs_key].values
    pred_values = pred_df[pred_label_key].values
    if len(true_values) != len(pred_values):
        raise ValueError(
            f"adata has {len(true_values)} cells and pred_df has {len(pred_values)} rows"
        )
    return evaluate_cell_types(
        pred_labels=pred_values,
        true_labels=true_values,
        owl_file=owl_file,
        idmap_file=idmap_file,
        clid2labelid_file=clid2labelid_file,
        skip_unknown_pred=skip_unknown_pred,
    )


def evaluate_predictions(
    pred_df: pd.DataFrame,
    true_labels: Sequence[Any],
    owl_file: Union[str, Path],
    pred_label_key: str = "cl_id",
    idmap_file: Optional[Union[str, Path]] = None,
    clid2labelid_file: Optional[Union[str, Path]] = None,
    skip_unknown_pred: bool = False,
    **kwargs,
) -> dict:
    """Score a prediction table. Extra keyword arguments are ignored."""
    if kwargs:
        ignored = ", ".join(sorted(kwargs))
        warnings.warn(
            f"evaluate_predictions ignored arguments: {ignored}. Use evaluate_cell_types.",
            DeprecationWarning,
            stacklevel=2,
        )
    if pred_label_key not in pred_df.columns:
        raise ValueError(f"pred_df has no column {pred_label_key}")
    return evaluate_cell_types(
        pred_labels=pred_df[pred_label_key].values,
        true_labels=true_labels,
        owl_file=owl_file,
        idmap_file=idmap_file,
        clid2labelid_file=clid2labelid_file,
        skip_unknown_pred=skip_unknown_pred,
    )
