"""
ocd — Overlapping Community Detection
---------------------------------------
Package inti untuk Common-Neighbor Based Overlapping Community Detection
(Khawaja et al. 2025) dengan ekstensi 2-Level Neighborhood Similarity.

Modul:
    similarity     — fungsi similarity dasar (Salton, Jaccard, CN score, dst)
    algorithm      — Stage 1-5 + pipeline Proposed/Original Method
    evaluation     — 5 metrik evaluasi (Q, EQ, Coverage, NMI, F1)
    comparison     — algoritma pembanding (CPM, Ego Networks, DEMON, SLPA, ANGEL)
    datasets       — loader dataset built-in + custom edge list
    visualization  — plot_communities (pie-wedge node, convex hull region)
"""

from .algorithm import (
    detect_overlapping_communities,
    detect_overlapping_communities_original,
    build_node_memberships,
)
from .evaluation import evaluate
from .comparison import (
    ALGORITHMS,
    run_cpm,
    run_ego_networks,
    run_demon,
    run_slpa,
    run_angel,
)
from .datasets import (
    DATASETS,
    load_karate_club,
    load_les_miserables,
    load_davis_southern_women,
    load_florentine_families,
    load_custom_edgelist,
)
from .visualization import plot_communities

__all__ = [
    "detect_overlapping_communities",
    "detect_overlapping_communities_original",
    "build_node_memberships",
    "evaluate",
    "ALGORITHMS",
    "run_cpm",
    "run_ego_networks",
    "run_demon",
    "run_slpa",
    "run_angel",
    "DATASETS",
    "load_karate_club",
    "load_les_miserables",
    "load_davis_southern_women",
    "load_florentine_families",
    "load_custom_edgelist",
    "plot_communities",
]
