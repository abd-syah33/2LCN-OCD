"""
ocd.similarity
--------------
Fungsi-fungsi similarity dasar yang dipakai di seluruh pipeline algoritma:
Salton/cosine index, Jaccard index, 2-hop neighborhood, clustering
coefficient, dan Common-Neighbor (CN) score.
"""

import math


def salton(a: set, b: set) -> float:
    """Salton / cosine similarity antara dua set."""
    denom = math.sqrt(len(a)) * math.sqrt(len(b))
    return len(a & b) / denom if denom > 0 else 0.0


def jaccard(a: set, b: set) -> float:
    """Jaccard similarity antara dua set."""
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def two_hop_neighbors(node, G) -> set:
    """
    N²(v): node yang persis 2 hop dari v (bukan v sendiri, bukan
    tetangga langsung v).
    """
    N_v = set(G.neighbors(node))
    two_hop = set()
    for u in N_v:
        two_hop.update(G.neighbors(u))
    two_hop.discard(node)
    two_hop -= N_v
    return two_hop


def clustering_coeff(node, G) -> float:
    """
    Local clustering coefficient CC(u) = 2*triangles / (d_u*(d_u-1)).
    Return 0 jika degree < 2 (tidak mungkin ada triangle).
    """
    N_u = list(G.neighbors(node))
    d_u = len(N_u)
    if d_u < 2:
        return 0.0
    triangle_edges = sum(
        1 for i in range(d_u) for j in range(i + 1, d_u)
        if G.has_edge(N_u[i], N_u[j])
    )
    return 2 * triangle_edges / (d_u * (d_u - 1))


def cn_score(node, community: set, G) -> int:
    """Common-Neighbor score: jumlah tetangga node yang ada di community."""
    return len(set(G.neighbors(node)) & community)


def unique_communities(node_to_comm: dict) -> list:
    """Deduplikasi list komunitas berdasarkan object identity."""
    return list({id(c): c for c in node_to_comm.values()}.values())
