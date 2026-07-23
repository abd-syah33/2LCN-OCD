"""
ocd.evaluation
--------------
5 metrik evaluasi untuk overlapping community detection:
  - Modularity (Q)                — standard Newman-Girvan
  - Overlapping Modularity (EQ)   — generalized modularity (Shen et al. 2009)
  - Coverage                      — adapted untuk overlapping community
  - NMI                           — Normalized Mutual Information (perlu ground truth)
  - F1-score                      — macro-average best-match F1 (perlu ground truth)
"""

import math
import networkx as nx

from .similarity import cn_score


# ══════════════════════════════════════════════════════════════════════════
# Overlapping Modularity (EQ, Shen et al. 2009)
# ══════════════════════════════════════════════════════════════════════════

def eval_overlapping_modularity(G, final_comms, node_memberships):
    """
    Overlapping Modularity (EQ) — generalized modularity untuk overlapping
    community (Shen et al. 2009), persis formula yang dipakai di paper asal:

        EQ = (1/2m) * Σ_ij [ (A_ij - k_i*k_j/2m) * (1/(O_i * O_j)) ]

    dimana O_i = jumlah komunitas yang diikuti node i.
    Nilai lebih tinggi = struktur overlapping lebih baik/koheren.
    """
    m = G.number_of_edges()
    if m == 0:
        return 0.0
    O = {n: len(comms) for n, comms in node_memberships.items()}
    node_in_comms = {}
    for idx, comm in enumerate(final_comms):
        for n in comm:
            node_in_comms.setdefault(n, set()).add(idx)
    Q = 0.0
    two_m = 2 * m
    for u in G.nodes():
        k_u = G.degree(u)
        for v in G.nodes():
            shared = node_in_comms.get(u, set()) & node_in_comms.get(v, set())
            if not shared:
                continue
            A_uv = 1 if G.has_edge(u, v) else 0
            expected = k_u * G.degree(v) / two_m
            Q += (A_uv - expected) / (O[u] * O[v])
    return Q / two_m


# ══════════════════════════════════════════════════════════════════════════
# Standard Modularity (Newman & Girvan 2004)
# ══════════════════════════════════════════════════════════════════════════

def eval_modularity(G, final_comms):
    """
    Standard Modularity (Newman & Girvan 2004) — untuk perbandingan dengan
    Overlapping Modularity. Karena formula asli membutuhkan partisi disjoint,
    setiap node overlap "diproyeksikan" ke SATU komunitas utama (primary):
    komunitas dengan rasio CN score TERNORMALISASI (CN / ukuran komunitas)
    tertinggi. Normalisasi ini penting — CN mentah cenderung bias memilih
    komunitas besar hanya karena jumlah anggotanya lebih banyak, bukan
    karena keterkaitan struktural yang lebih kuat.
    """
    assigned = {}
    for n in G.nodes():
        candidates = [c for c in final_comms if n in c]
        if not candidates:
            assigned[n] = frozenset([n])
        elif len(candidates) == 1:
            assigned[n] = candidates[0]
        else:
            best_c, best_score = candidates[0], -1.0
            for c in candidates:
                score = cn_score(n, c, G) / len(c)     # normalisasi ukuran
                if score > best_score:
                    best_score, best_c = score, c
            assigned[n] = best_c

    groups = {}
    for n, c in assigned.items():
        groups.setdefault(id(c), set()).add(n)
    partition = list(groups.values())

    try:
        return nx.algorithms.community.quality.modularity(G, partition)
    except Exception:
        return 0.0


# ══════════════════════════════════════════════════════════════════════════
# Coverage (adapted untuk overlapping community)
# ══════════════════════════════════════════════════════════════════════════

def eval_coverage(G, final_comms):
    if len(final_comms) <= 1:
        return 0.0
    node_comm_idx = {}
    for idx, comm in enumerate(final_comms):
        for n in comm:
            node_comm_idx.setdefault(n, set()).add(idx)
    intra = sum(1 for u, v in G.edges()
                if node_comm_idx.get(u, set()) & node_comm_idx.get(v, set()))
    return intra / G.number_of_edges()


# ══════════════════════════════════════════════════════════════════════════
# NMI (butuh ground truth)
# ══════════════════════════════════════════════════════════════════════════

def _conditional_entropy_col(xk, yl, n):
    c = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for xi, yi in zip(xk, yl):
        c[(xi, yi)] += 1
    h_joint = 0.0
    h_yl = 0.0
    for (x, y), cnt in c.items():
        if cnt == 0:
            continue
        p = cnt / n
        h_joint -= p * math.log2(p)
    for y in (0, 1):
        py = (c[(0, y)] + c[(1, y)]) / n
        if py > 0:
            h_yl -= py * math.log2(py)
    return h_joint - h_yl


def _h(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _comm_to_binary(comm, nodes):
    node_set = set(comm)
    return [1 if n in node_set else 0 for n in nodes]


def eval_nmi(final_comms, ground_truth, nodes):
    n = len(nodes)

    def _vectors(comms):
        return [_comm_to_binary(c, nodes) for c in comms]

    def _entropy(vec):
        p1 = sum(vec) / n
        return _h(p1)

    def _best_conditional(xk_vec, yl_vecs):
        return min(_conditional_entropy_col(xk_vec, yl, n) for yl in yl_vecs)

    X_vecs = _vectors(final_comms)
    Y_vecs = _vectors(ground_truth)

    def _sum_ratio(a_vecs, b_vecs):
        total = 0.0
        for av in a_vecs:
            h_a = _entropy(av)
            if h_a == 0:
                continue
            total += _best_conditional(av, b_vecs) / h_a
        return total / len(a_vecs) if a_vecs else 0.0

    nmi = 1.0 - 0.5 * (_sum_ratio(X_vecs, Y_vecs) + _sum_ratio(Y_vecs, X_vecs))
    return max(0.0, nmi)


# ══════════════════════════════════════════════════════════════════════════
# F1-score (butuh ground truth)
# ══════════════════════════════════════════════════════════════════════════

def eval_f1(final_comms, ground_truth):
    if not final_comms or not ground_truth:
        return 0.0

    def _f1_pair(a, b):
        inter = len(a & b)
        if inter == 0:
            return 0.0
        return 2 * inter / (len(a) + len(b))

    det_scores = [max(_f1_pair(det, gt) for gt in ground_truth) for det in final_comms]
    gt_scores = [max(_f1_pair(gt, det) for det in final_comms) for gt in ground_truth]
    return (sum(det_scores) / len(det_scores) + sum(gt_scores) / len(gt_scores)) / 2


# ══════════════════════════════════════════════════════════════════════════
# Entry point evaluasi gabungan
# ══════════════════════════════════════════════════════════════════════════

def evaluate(G, final_comms, node_memberships, ground_truth=None):
    """
    Jalankan seluruh 5 metrik evaluasi sekaligus. NMI & F1 mengembalikan
    None jika ground_truth tidak tersedia.
    """
    nodes = list(G.nodes())
    Q = eval_modularity(G, final_comms)
    EQ = eval_overlapping_modularity(G, final_comms, node_memberships)
    coverage = eval_coverage(G, final_comms)
    if ground_truth is not None:
        nmi = eval_nmi(final_comms, ground_truth, nodes)
        f1 = eval_f1(final_comms, ground_truth)
    else:
        nmi = None
        f1 = None
    return {
        "modularity": Q,
        "overlapping_modularity": EQ,
        "coverage": coverage,
        "nmi": nmi,
        "f1": f1,
    }
