"""Cell Ontology index and label resolution.

Build a parent map and name index from cl.owl. Resolve a CL id or a cell-type
name to one CL id for hierarchical metrics.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from .hierarchical_metrics import UNKNOWN_TEXT, normalize_clid

CLID_RE = re.compile(r"CL[_:]\d+")


def _normalize_name_key(name: str) -> str:
    return str(name).strip().lower()


def _register_name(name_to_clid: Dict[str, str], name: str, clid: str) -> None:
    text = str(name).strip()
    if not text:
        return
    name_to_clid.setdefault(text, clid)
    lower = _normalize_name_key(text)
    if lower and lower not in name_to_clid:
        name_to_clid[lower] = clid


@dataclass
class CellOntologyIndex:
    """Parsed cl.owl: parent links and a name index."""

    parent_map: Dict[str, Set[str]]
    ontology_nodes: Set[str] = field(default_factory=set)
    name_to_clid: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_owl(cls, owl_file: str | Path) -> "CellOntologyIndex":
        import rdflib
        from rdflib.namespace import RDFS

        oboinowl = rdflib.Namespace("http://www.geneontology.org/formats/oboInOwl#")
        synonym_predicates = {
            RDFS.label,
            oboinowl.hasExactSynonym,
            oboinowl.hasRelatedSynonym,
            oboinowl.hasBroadSynonym,
            oboinowl.hasNarrowSynonym,
        }

        graph = rdflib.Graph()
        graph.parse(str(owl_file), format="xml")

        parent_map: Dict[str, Set[str]] = {}
        name_to_clid: Dict[str, str] = {}

        for subject, predicate, obj in graph:
            child = normalize_clid(subject)
            parent = normalize_clid(obj)
            if (
                predicate == RDFS.subClassOf
                and child is not None
                and parent is not None
                and child != parent
            ):
                parent_map.setdefault(child, set()).add(parent)
                parent_map.setdefault(parent, set())

            subj_clid = normalize_clid(subject)
            if subj_clid is None:
                continue
            if predicate in synonym_predicates:
                label = str(obj).strip()
                if label and label.lower() not in UNKNOWN_TEXT:
                    _register_name(name_to_clid, label, subj_clid)

        ontology_nodes: Set[str] = set(parent_map)
        for parents in parent_map.values():
            ontology_nodes.update(parents)

        return cls(
            parent_map=parent_map,
            ontology_nodes=ontology_nodes,
            name_to_clid=name_to_clid,
        )

    def with_idmap(
        self,
        idmap_file: Optional[str | Path] = None,
        clid2labelid_file: Optional[str | Path] = None,
    ) -> "CellOntologyIndex":
        """Return a copy whose name index also contains the optional id maps."""
        if not idmap_file and not clid2labelid_file:
            return self

        merged_names = dict(self.name_to_clid)
        if idmap_file and Path(idmap_file).exists():
            with open(idmap_file, "rb") as handle:
                name_to_lid = pickle.load(handle)
            lid_to_clid: Dict[int, str] = {}
            if clid2labelid_file and Path(clid2labelid_file).exists():
                with open(clid2labelid_file, "rb") as handle:
                    clid2labelid = pickle.load(handle)
                for clid_raw, lid in clid2labelid.items():
                    clid = normalize_clid(clid_raw)
                    if clid is not None:
                        lid_to_clid[int(lid)] = clid
            for name, lid in name_to_lid.items():
                clid = lid_to_clid.get(int(lid))
                if clid is not None:
                    _register_name(merged_names, str(name), clid)

        return CellOntologyIndex(
            parent_map=self.parent_map,
            ontology_nodes=set(self.ontology_nodes),
            name_to_clid=merged_names,
        )


class LabelResolver:
    """Resolve a cell-type name or CL id to one CL id."""

    def __init__(self, index: CellOntologyIndex):
        self._index = index

    def resolve(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, float):
            import math
            if math.isnan(value):
                return None

        text = str(value).strip()
        if text.lower() in UNKNOWN_TEXT:
            return None

        clid = normalize_clid(value)
        if clid is not None:
            return clid

        if text in self._index.name_to_clid:
            return self._index.name_to_clid[text]

        lower = _normalize_name_key(text)
        return self._index.name_to_clid.get(lower)

    def resolve_batch(self, values: Sequence[Any]) -> List[Optional[str]]:
        return [self.resolve(v) for v in values]


def parse_cell_ontology_owl(owl_file: str | Path) -> Dict[str, Set[str]]:
    """Return only the parent map."""
    return CellOntologyIndex.from_owl(owl_file).parent_map
