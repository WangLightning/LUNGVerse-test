"""
Hierarchical annotation metrics for Cell Ontology evaluation.

Supports:
1. Matrix mode on a fixed ancestor subgraph (model valid_ids).
2. OWL dynamic evaluation graph: G_eval = P union T union A from cl.owl.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


UNKNOWN_LABEL = -1
UNKNOWN_TEXT = {"", "unknown", "unk", "none", "nan", "n/a", "na"}
CLID_RE = re.compile(r"CL[_:]\d+")


NodeId = Hashable


@dataclass(frozen=True)
class MetricResult:
    exact_macro_f1: float
    exact_micro_f1: float
    h_precision: float
    h_recall: float
    h_f1: float
    lca_precision: float
    lca_recall: float
    lca_f1: float
    hcm_precision: float
    hcm_recall: float
    hcm_f1: float
    n_total: int
    n_evaluated: int
    n_unknown_pred: int
    n_true_oov: int = 0

    def as_dict(self) -> Dict[str, float | int]:
        return {
            "exact_macro_f1": self.exact_macro_f1,
            "exact_micro_f1": self.exact_micro_f1,
            "h_precision": self.h_precision,
            "h_recall": self.h_recall,
            "h_f1": self.h_f1,
            "lca_precision": self.lca_precision,
            "lca_recall": self.lca_recall,
            "lca_f1": self.lca_f1,
            "hcm_precision": self.hcm_precision,
            "hcm_recall": self.hcm_recall,
            "hcm_f1": self.hcm_f1,
            "n_total": self.n_total,
            "n_evaluated": self.n_evaluated,
            "n_unknown_pred": self.n_unknown_pred,
            "n_true_oov": self.n_true_oov,
        }


@dataclass(frozen=True)
class EvaluationGraphMetadata:
    n_pred_clids: int
    n_true_clids: int
    n_eval_nodes: int
    n_excluded_common_ancestors: int
    excluded_clids: List[str]
    true_oov_count: int
    true_coverage: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_pred_clids": self.n_pred_clids,
            "n_true_clids": self.n_true_clids,
            "n_eval_nodes": self.n_eval_nodes,
            "n_excluded_common_ancestors": self.n_excluded_common_ancestors,
            "excluded_clids": self.excluded_clids,
            "true_oov_count": self.true_oov_count,
            "true_coverage": self.true_coverage,
            "root_policy": "exclude_common_proper_ancestors_of_P_union_T",
            "lca_policy": "single_label_dag_shortest_path_all_tied_lcas",
            "hcm_policy": "author_hierarchical_confusion_matrix_single_label_node_adapter",
        }


def normalize_clid(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in UNKNOWN_TEXT:
        return None
    match = CLID_RE.search(text)
    if match:
        text = match.group(0)
    if text.startswith("CL_"):
        text = text.replace("_", ":", 1)
    if text.startswith("CL:"):
        return text
    return None


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def _sort_key(value: object) -> str:
    return "" if value is None else str(value)


class HierarchicalMetrics:
    """
    Trial implementation of exact F1, hF, LCA-F1 and HCM-F1 for single-label output.

    anc_sub convention:
        anc_sub[i, j] == 1 iff node_ids[j] is an ancestor of node_ids[i],
        including self.

    excluded_node_ids are retained in the graph for connectivity, paths and LCA,
    but removed from scoring sets used by hF, LCA-F1 and HCM-F1.
    """

    def __init__(
        self,
        anc_sub: np.ndarray,
        node_ids: Optional[Sequence[NodeId]] = None,
        valid_ids: Optional[Sequence[NodeId]] = None,
        excluded_node_ids: Optional[Iterable[NodeId]] = None,
        exclude_local_roots: Optional[bool] = None,
    ) -> None:
        self.anc_sub = np.asarray(anc_sub, dtype=bool)
        if self.anc_sub.ndim != 2 or self.anc_sub.shape[0] != self.anc_sub.shape[1]:
            raise ValueError("anc_sub must be a square ancestor matrix")

        if node_ids is None:
            node_ids = valid_ids
        if node_ids is None:
            raise ValueError("node_ids or valid_ids must be provided")

        self.node_ids = list(node_ids)
        if len(self.node_ids) != self.anc_sub.shape[0]:
            raise ValueError("node_ids length must match anc_sub shape")

        self.node_to_local = {node_id: i for i, node_id in enumerate(self.node_ids)}
        # Legacy aliases used by older tests.
        self.valid_ids = self.node_ids
        self.lid_to_local = self.node_to_local

        if exclude_local_roots:
            # Backward-compatible option only. New code should pass explicit roots.
            depth = self.anc_sub.sum(axis=1).astype(np.int32) - 1
            inferred = {self.node_ids[i] for i in np.where(depth == 0)[0]}
            self.excluded_node_ids = inferred | set(excluded_node_ids or [])
        else:
            self.excluded_node_ids = set(excluded_node_ids or [])

        self._excluded_locals = {
            self.node_to_local[node_id]
            for node_id in self.excluded_node_ids
            if node_id in self.node_to_local
        }
        self.depth = self.anc_sub.sum(axis=1).astype(np.int32) - 1
        self._parents = self._build_direct_parents()
        self._path_cache: Dict[int, List[Tuple[int, ...]]] = {}
        self._ancestor_distance_cache: Dict[int, Dict[int, int]] = {}
        self._hcm_graph = None
        self._hcm_path_cache: Dict[int, List[List[object]]] = {}
        self._hcm_pair_cache: Dict[Tuple[Optional[int], int], Tuple[int, int, int, int]] = {}

    def evaluate(
        self,
        pred_ids: Sequence[object],
        true_ids: Sequence[object],
        skip_unknown_pred: bool = False,
    ) -> MetricResult:
        if len(pred_ids) != len(true_ids):
            raise ValueError("pred_ids and true_ids must have the same length")

        valid_true_mask = [self._node_to_local_or_none(t) is not None for t in true_ids]
        if skip_unknown_pred:
            valid_true_mask = [
                keep and self._node_to_local_or_none(p) is not None
                for keep, p in zip(valid_true_mask, pred_ids)
            ]

        pred_eval = [p for p, keep in zip(pred_ids, valid_true_mask) if keep]
        true_eval = [t for t, keep in zip(true_ids, valid_true_mask) if keep]
        n_true_oov = int(sum(self._is_known_true(t) and self._node_to_local_or_none(t) is None for t in true_ids))
        n_unknown_pred = int(sum(self._node_to_local_or_none(p) is None for p in pred_ids))

        if not true_eval:
            return MetricResult(
                exact_macro_f1=0.0,
                exact_micro_f1=0.0,
                h_precision=0.0,
                h_recall=0.0,
                h_f1=0.0,
                lca_precision=0.0,
                lca_recall=0.0,
                lca_f1=0.0,
                hcm_precision=0.0,
                hcm_recall=0.0,
                hcm_f1=0.0,
                n_total=int(len(true_ids)),
                n_evaluated=0,
                n_unknown_pred=n_unknown_pred,
                n_true_oov=n_true_oov,
            )

        exact = self.exact_f1(pred_eval, true_eval)
        hf = self.hierarchical_f(pred_eval, true_eval)
        flca = self.flca(pred_eval, true_eval)
        hcm = self.hcm_f1(pred_eval, true_eval)

        return MetricResult(
            exact_macro_f1=exact["macro_f1"],
            exact_micro_f1=exact["micro_f1"],
            h_precision=hf["h_precision"],
            h_recall=hf["h_recall"],
            h_f1=hf["h_f1"],
            lca_precision=flca["lca_precision"],
            lca_recall=flca["lca_recall"],
            lca_f1=flca["lca_f1"],
            hcm_precision=hcm["hcm_precision"],
            hcm_recall=hcm["hcm_recall"],
            hcm_f1=hcm["hcm_f1"],
            n_total=int(len(true_ids)),
            n_evaluated=int(len(true_eval)),
            n_unknown_pred=n_unknown_pred,
            n_true_oov=n_true_oov,
        )

    def exact_f1(self, pred_ids: Sequence[object], true_ids: Sequence[object]) -> Dict[str, float]:
        labels = sorted(set(pred_ids) | set(true_ids), key=_sort_key)
        per_label_f1 = []
        total_correct = sum(p == t for p, t in zip(pred_ids, true_ids))
        for label in labels:
            tp = sum(p == label and t == label for p, t in zip(pred_ids, true_ids))
            fp = sum(p == label and t != label for p, t in zip(pred_ids, true_ids))
            fn = sum(p != label and t == label for p, t in zip(pred_ids, true_ids))
            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            per_label_f1.append(_f1(precision, recall))
        return {
            "macro_f1": float(np.mean(per_label_f1)) if per_label_f1 else 0.0,
            "micro_f1": _safe_div(total_correct, len(true_ids)),
        }

    def hierarchical_f(self, pred_ids: Sequence[object], true_ids: Sequence[object]) -> Dict[str, float]:
        """Kiritchenko-style ancestor-expanded micro hierarchical F1."""
        intersection_total = 0
        pred_total = 0
        true_total = 0

        for pred_id, true_id in zip(pred_ids, true_ids):
            pred_set = self._ancestor_set_by_node(pred_id)
            true_set = self._ancestor_set_by_node(true_id)
            intersection_total += len(pred_set & true_set)
            pred_total += len(pred_set)
            true_total += len(true_set)

        precision = _safe_div(intersection_total, pred_total)
        recall = _safe_div(intersection_total, true_total)
        return {
            "h_precision": precision,
            "h_recall": recall,
            "h_f1": _f1(precision, recall),
        }

    def flca(self, pred_ids: Sequence[object], true_ids: Sequence[object]) -> Dict[str, float]:
        """
        Single-label DAG-aware LCA-F1 on the current evaluation graph.

        For each true/pred pair, select all LCAs minimizing the summed upward
        shortest-path distance from prediction and truth. Scoring uses the
        union of nodes on shortest paths from each endpoint to the selected
        LCA set. Excluded common ancestors can be used as LCAs/connectors but
        are removed from the final scoring sets.
        """
        p_scores = []
        r_scores = []
        f_scores = []

        for pred_id, true_id in zip(pred_ids, true_ids):
            p_local = self._node_to_local_or_none(pred_id)
            t_local = self._node_to_local_or_none(true_id)
            if p_local is None or t_local is None:
                p_scores.append(0.0)
                r_scores.append(0.0)
                f_scores.append(0.0)
                continue

            lca_locals = self._best_lca_locals(p_local, t_local)
            if not lca_locals:
                p_scores.append(0.0)
                r_scores.append(0.0)
                f_scores.append(0.0)
                continue

            pred_aug = self._nodes_on_shortest_paths_to_lcas(p_local, lca_locals)
            true_aug = self._nodes_on_shortest_paths_to_lcas(t_local, lca_locals)
            inter = len(pred_aug & true_aug)
            precision = _safe_div(inter, len(pred_aug))
            recall = _safe_div(inter, len(true_aug))
            p_scores.append(precision)
            r_scores.append(recall)
            f_scores.append(_f1(precision, recall))

        return {
            "lca_precision": float(np.mean(p_scores)) if p_scores else 0.0,
            "lca_recall": float(np.mean(r_scores)) if r_scores else 0.0,
            "lca_f1": float(np.mean(f_scores)) if f_scores else 0.0,
        }

    def hcm_f1(self, pred_ids: Sequence[object], true_ids: Sequence[object]) -> Dict[str, float]:
        """
        Author-backed single-label hierarchical confusion matrix F1.

        The Riehl et al. implementation scores prediction paths. This adapter
        converts each predicted node into all root-to-node paths on a compressed
        scoring graph, evaluates each candidate path with the author package,
        and keeps the most benevolent result for the sample.
        """
        tp_total = 0
        tn_total = 0
        fp_total = 0
        fn_total = 0

        for pred_id, true_id in zip(pred_ids, true_ids):
            p_local = self._node_to_local_or_none(pred_id)
            t_local = self._node_to_local_or_none(true_id)
            if t_local is None:
                continue

            tp_h, tn_h, fp_h, fn_h = self._author_hcm_for_pair(p_local, t_local)
            tp_total += tp_h
            tn_total += tn_h
            fp_total += fp_h
            fn_total += fn_h

        precision = _safe_div(tp_total, tp_total + fp_total)
        recall = _safe_div(tp_total, tp_total + fn_total)
        return {
            "hcm_precision": precision,
            "hcm_recall": recall,
            "hcm_f1": _f1(precision, recall),
            "hcm_tp": int(tp_total),
            "hcm_tn": int(tn_total),
            "hcm_fp": int(fp_total),
            "hcm_fn": int(fn_total),
        }

    def per_case_sample(
        self,
        pred_ids: Sequence[object],
        true_ids: Sequence[object],
        max_rows: int = 100,
    ) -> List[Dict[str, object]]:
        rows = []
        for idx, (pred_id, true_id) in enumerate(zip(pred_ids, true_ids)):
            if len(rows) >= max_rows:
                break
            if self._node_to_local_or_none(true_id) is None:
                continue
            pred_set = self._ancestor_set_by_node(pred_id)
            true_set = self._ancestor_set_by_node(true_id)
            rows.append(
                {
                    "index": idx,
                    "true_id": "" if true_id is None else str(true_id),
                    "pred_id": "" if pred_id is None else str(pred_id),
                    "exact_match": bool(pred_id == true_id),
                    "n_true_ancestors": len(true_set),
                    "n_pred_ancestors": len(pred_set),
                    "n_shared_ancestors": len(true_set & pred_set),
                }
            )
        return rows

    def _is_known_true(self, value: object) -> bool:
        if value is None:
            return False
        if value == UNKNOWN_LABEL:
            return False
        if isinstance(value, str) and value.strip().lower() in UNKNOWN_TEXT:
            return False
        return True

    def _node_to_local_or_none(self, node_id: object) -> Optional[int]:
        if node_id is None or node_id == UNKNOWN_LABEL:
            return None
        return self.node_to_local.get(node_id)

    def _ancestor_set_by_node(self, node_id: object) -> set[int]:
        local = self._node_to_local_or_none(node_id)
        if local is None:
            return set()
        return self._ancestor_set(local)

    def _ancestor_set(self, local: int) -> set[int]:
        mask = self.anc_sub[local].copy()
        nodes = set(np.where(mask)[0].astype(int).tolist())
        return nodes - self._excluded_locals

    def _ancestor_distances(self, local: int) -> Dict[int, int]:
        """
        Shortest upward distances from local to all ancestors, including self.

        Edges follow the reconstructed direct child -> parent DAG. The ancestor
        matrix is still the source of truth for reachability; this cache only
        gives shortest edge counts needed by DAG LCA-F1.
        """
        if local in self._ancestor_distance_cache:
            return self._ancestor_distance_cache[local]

        distances = {local: 0}
        queue = deque([local])
        while queue:
            child = queue.popleft()
            next_distance = distances[child] + 1
            for parent in self._parents[child]:
                if parent not in distances or next_distance < distances[parent]:
                    distances[parent] = next_distance
                    queue.append(parent)

        self._ancestor_distance_cache[local] = distances
        return distances

    def _best_lca_locals(self, local_a: int, local_b: int) -> Set[int]:
        dist_a = self._ancestor_distances(local_a)
        dist_b = self._ancestor_distances(local_b)
        common = set(dist_a) & set(dist_b)
        if not common:
            return set()

        best_score = min(dist_a[candidate] + dist_b[candidate] for candidate in common)
        return {
            candidate
            for candidate in common
            if dist_a[candidate] + dist_b[candidate] == best_score
        }

    def _nodes_on_shortest_paths_to_lcas(self, node_local: int, lca_locals: Set[int]) -> set[int]:
        node_distances = self._ancestor_distances(node_local)
        nodes: Set[int] = set()

        for lca_local in lca_locals:
            distance_to_lca = node_distances.get(lca_local)
            if distance_to_lca is None:
                continue

            for candidate, distance_to_candidate in node_distances.items():
                candidate_distances = self._ancestor_distances(candidate)
                candidate_to_lca = candidate_distances.get(lca_local)
                if candidate_to_lca is None:
                    continue
                if distance_to_candidate + candidate_to_lca == distance_to_lca:
                    nodes.add(candidate)

        return nodes - self._excluded_locals

    def _build_direct_parents(self) -> List[List[int]]:
        parents: List[List[int]] = []
        n = self.anc_sub.shape[0]
        for child in range(n):
            ancestor_ids = [a for a in np.where(self.anc_sub[child])[0].astype(int).tolist() if a != child]
            direct = []
            for candidate in ancestor_ids:
                has_intermediate = False
                for other in ancestor_ids:
                    if other == candidate:
                        continue
                    if self.anc_sub[child, other] and self.anc_sub[other, candidate]:
                        has_intermediate = True
                        break
                if not has_intermediate:
                    direct.append(candidate)
            parents.append(direct)
        return parents

    def _paths_to_root(self, local: Optional[int]) -> List[Tuple[int, ...]]:
        if local is None:
            return [tuple()]
        if local in self._path_cache:
            return self._path_cache[local]
        parents = self._parents[local]
        if not parents:
            paths = [(local,)]
        else:
            paths = []
            for parent in parents:
                for parent_path in self._paths_to_root(parent):
                    paths.append(parent_path + (local,))
        self._path_cache[local] = paths
        return paths

    def _score_path_set(self, path: Iterable[int]) -> set[int]:
        return set(int(x) for x in path) - self._excluded_locals

    def _author_hcm_for_pair(self, pred_local: Optional[int], true_local: int) -> Tuple[int, int, int, int]:
        cache_key = (pred_local, true_local)
        if cache_key in self._hcm_pair_cache:
            return self._hcm_pair_cache[cache_key]

        if true_local in self._excluded_locals:
            result = (0, 0, 0, 0)
            self._hcm_pair_cache[cache_key] = result
            return result

        if pred_local is None or pred_local in self._excluded_locals:
            result = (0, 0, 0, self._shortest_hcm_path_length(true_local))
            self._hcm_pair_cache[cache_key] = result
            return result

        pred_paths = self._hcm_paths_from_root(pred_local)
        if not pred_paths:
            result = (0, 0, 0, self._shortest_hcm_path_length(true_local))
            self._hcm_pair_cache[cache_key] = result
            return result

        best_result: Optional[Tuple[int, int, int, int]] = None
        best_key: Optional[Tuple[int, int, int, int, str]] = None
        for pred_path in pred_paths:
            candidate = self._author_hcm_for_pred_path(true_local, pred_path)
            tp_h, tn_h, fp_h, fn_h = candidate
            key = (
                tp_h,
                -(fp_h + fn_h),
                tn_h,
                -len(pred_path),
                self._stable_path_key(pred_path),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_result = candidate

        result = best_result or (0, 0, 0, self._shortest_hcm_path_length(true_local))
        self._hcm_pair_cache[cache_key] = result
        return result

    def _author_hcm_for_pred_path(self, true_local: int, pred_path: List[object]) -> Tuple[int, int, int, int]:
        try:
            from hierarchical_confusion_matrix import determineHierarchicalConfusionMatrix
        except ImportError as exc:
            raise ImportError(
                "hierarchical-confusion-matrix is required for author-backed HCM-F1. "
                "Install it with: pip install hierarchical-confusion-matrix"
            ) from exc

        true_node = self._hcm_node(true_local)
        if not self._hcm_paths_from_root(true_local):
            return (0, 0, 0, 0)

        matrix = determineHierarchicalConfusionMatrix(
            self._get_hcm_graph(),
            [true_node],
            [list(pred_path)],
        )
        values = [int(x) for x in matrix.tolist()]
        return values[0], values[1], values[2], values[3]

    def _shortest_hcm_path_length(self, local: int) -> int:
        paths = self._hcm_paths_from_root(local)
        if not paths:
            return 0
        return min(len(path) - 1 for path in paths)

    def _hcm_paths_from_root(self, local: int) -> List[List[object]]:
        if local in self._hcm_path_cache:
            return self._hcm_path_cache[local]
        if local in self._excluded_locals:
            self._hcm_path_cache[local] = []
            return []

        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError("networkx is required for author-backed HCM-F1") from exc

        graph = self._get_hcm_graph()
        target = self._hcm_node(local)
        if target not in graph:
            paths: List[List[object]] = []
        else:
            try:
                paths = [list(path) for path in nx.all_simple_paths(graph, source="root", target=target)]
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                paths = []
        paths = sorted(paths, key=lambda path: (len(path), self._stable_path_key(path)))
        self._hcm_path_cache[local] = paths
        return paths

    def _get_hcm_graph(self):
        if self._hcm_graph is not None:
            return self._hcm_graph

        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError("networkx is required for author-backed HCM-F1") from exc

        graph = nx.DiGraph()
        graph.add_node("root")
        for local in range(len(self.node_ids)):
            if local not in self._excluded_locals:
                graph.add_node(self._hcm_node(local))

        for child in range(len(self.node_ids)):
            if child in self._excluded_locals:
                continue
            scoring_parents = self._nearest_hcm_scoring_parents(child)
            if not scoring_parents:
                graph.add_edge("root", self._hcm_node(child))
            else:
                for parent in sorted(scoring_parents):
                    graph.add_edge(self._hcm_node(parent), self._hcm_node(child))

        self._hcm_graph = graph
        return graph

    def _nearest_hcm_scoring_parents(self, child: int) -> Set[int]:
        scoring_parents: Set[int] = set()
        seen: Set[int] = set()
        stack = list(self._parents[child])
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            if parent in self._excluded_locals:
                stack.extend(self._parents[parent])
            else:
                scoring_parents.add(parent)
        return scoring_parents

    def _hcm_node(self, local: int) -> Tuple[str, NodeId]:
        return ("node", self.node_ids[local])

    def _stable_path_key(self, path: Sequence[object]) -> str:
        return "|".join(str(node) for node in path)

    def _best_path_pair(
        self,
        true_paths: List[Tuple[int, ...]],
        pred_paths: List[Tuple[int, ...]],
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        best_pair = (true_paths[0] if true_paths else tuple(), pred_paths[0] if pred_paths else tuple())
        best_key = (-1, -10**9, -10**9)
        for t_path in true_paths:
            t_set = self._score_path_set(t_path)
            for p_path in pred_paths:
                p_set = self._score_path_set(p_path)
                shared = len(t_set & p_set)
                mismatch = len(t_set ^ p_set)
                depth_sum = len(t_set) + len(p_set)
                key = (shared, -mismatch, depth_sum)
                if key > best_key:
                    best_key = key
                    best_pair = (t_path, p_path)
        return best_pair


class OntologyEvaluationGraph:
    """
    Full Cell Ontology based evaluation graph.

    G_eval contains:
        P: non-unknown predicted CLIDs observed in the evaluated dataset.
        T: non-unknown true CLIDs observed in the evaluated dataset.
        A: all ancestors of P union T in cl.owl.
    """

    def __init__(
        self,
        parent_map: Dict[str, Set[str]],
        pred_clids: Sequence[Optional[str]],
        true_clids: Sequence[Optional[str]],
        root_policy: str = "common_ancestors",
    ) -> None:
        self.parent_map = parent_map
        self.ontology_nodes = set(parent_map)
        for parents in parent_map.values():
            self.ontology_nodes.update(parents)

        self.pred_clids = [normalize_clid(x) for x in pred_clids]
        self.true_clids = [normalize_clid(x) for x in true_clids]
        self.pred_set = {x for x in self.pred_clids if x in self.ontology_nodes}
        self.true_set = {x for x in self.true_clids if x in self.ontology_nodes}
        self.seed_nodes = self.pred_set | self.true_set
        self.true_oov_count = sum(x is not None and x not in self.ontology_nodes for x in self.true_clids)

        self._ancestor_cache: Dict[str, Set[str]] = {}
        self.eval_nodes = self._build_eval_nodes()
        self.ancestor_nodes = self.eval_nodes - self.seed_nodes
        self.excluded_nodes = self._select_excluded_nodes(root_policy)

        self.node_ids = sorted(self.eval_nodes)
        self.node_to_local = {node_id: i for i, node_id in enumerate(self.node_ids)}
        self.anc_sub = self._build_ancestor_matrix()
        self.metrics = HierarchicalMetrics(
            anc_sub=self.anc_sub,
            node_ids=self.node_ids,
            excluded_node_ids=self.excluded_nodes,
        )

    @classmethod
    def from_index(
        cls,
        index: "CellOntologyIndex",
        pred_clids: Sequence[Optional[str]],
        true_clids: Sequence[Optional[str]],
        root_policy: str = "common_ancestors",
    ) -> "OntologyEvaluationGraph":
        from .ontology_index import CellOntologyIndex

        if not isinstance(index, CellOntologyIndex):
            raise TypeError("index must be a CellOntologyIndex instance")
        return cls(
            parent_map=index.parent_map,
            pred_clids=pred_clids,
            true_clids=true_clids,
            root_policy=root_policy,
        )

    @classmethod
    def from_owl(
        cls,
        owl_file: str | Path,
        pred_clids: Sequence[Optional[str]],
        true_clids: Sequence[Optional[str]],
        root_policy: str = "common_ancestors",
    ) -> "OntologyEvaluationGraph":
        from .ontology_index import CellOntologyIndex

        return cls.from_index(
            CellOntologyIndex.from_owl(owl_file),
            pred_clids=pred_clids,
            true_clids=true_clids,
            root_policy=root_policy,
        )

    def evaluate(self, skip_unknown_pred: bool = False) -> MetricResult:
        return self.metrics.evaluate(
            pred_ids=self.pred_clids,
            true_ids=self.true_clids,
            skip_unknown_pred=skip_unknown_pred,
        )

    def metadata(self) -> EvaluationGraphMetadata:
        n_true_known = sum(x is not None for x in self.true_clids)
        true_coverage = _safe_div(n_true_known - self.true_oov_count, n_true_known)
        return EvaluationGraphMetadata(
            n_pred_clids=len(self.pred_set),
            n_true_clids=len(self.true_set),
            n_eval_nodes=len(self.eval_nodes),
            n_excluded_common_ancestors=len(self.excluded_nodes),
            excluded_clids=sorted(self.excluded_nodes),
            true_oov_count=int(self.true_oov_count),
            true_coverage=true_coverage,
        )

    def node_table(self) -> List[Dict[str, object]]:
        rows = []
        for clid in self.node_ids:
            rows.append(
                {
                    "cl_id": clid,
                    "is_pred": clid in self.pred_set,
                    "is_true": clid in self.true_set,
                    "is_ancestor": clid in self.ancestor_nodes,
                    "is_excluded": clid in self.excluded_nodes,
                    "n_eval_ancestors_including_self": int(self.anc_sub[self.node_to_local[clid]].sum()),
                }
            )
        return rows

    def per_case_sample(self, max_rows: int = 100) -> List[Dict[str, object]]:
        return self.metrics.per_case_sample(
            pred_ids=self.pred_clids,
            true_ids=self.true_clids,
            max_rows=max_rows,
        )

    def _build_eval_nodes(self) -> Set[str]:
        nodes = set(self.seed_nodes)
        for clid in self.seed_nodes:
            nodes.update(self.ancestors(clid))
        return nodes

    def _select_excluded_nodes(self, root_policy: str) -> Set[str]:
        if root_policy != "common_ancestors":
            raise ValueError(f"unsupported root_policy: {root_policy}")
        if not self.seed_nodes:
            return set()
        common: Optional[Set[str]] = None
        for clid in self.seed_nodes:
            proper_ancestors = self.ancestors(clid)
            common = set(proper_ancestors) if common is None else common & proper_ancestors
        return common or set()

    def _build_ancestor_matrix(self) -> np.ndarray:
        n = len(self.node_ids)
        anc = np.zeros((n, n), dtype=np.int8)
        eval_node_set = set(self.node_ids)
        for i, clid in enumerate(self.node_ids):
            ancestors = (self.ancestors(clid) & eval_node_set) | {clid}
            for ancestor in ancestors:
                j = self.node_to_local[ancestor]
                anc[i, j] = 1
        return anc

    def ancestors(self, clid: str) -> Set[str]:
        if clid in self._ancestor_cache:
            return self._ancestor_cache[clid]
        seen: Set[str] = set()
        stack = list(self.parent_map.get(clid, set()))
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            stack.extend(self.parent_map.get(parent, set()) - seen)
        self._ancestor_cache[clid] = seen
        return seen


def parse_cell_ontology_owl(owl_file: str | Path) -> Dict[str, Set[str]]:
    """Parse cl.owl parent map (delegates to ontology_index)."""
    from .ontology_index import parse_cell_ontology_owl as _parse

    return _parse(owl_file)
