"""
ocd.algorithm
-------------
Implementasi lengkap Stage 1-5 dari Common-Neighbor Based Overlapping
Community Detection (Khawaja et al. 2025), plus ekstensi Proposed Method
(2-Level Neighborhood Similarity).

Stage 1  : Graph initialization & similarity computation
Stage 2  : Community formation berdasar edge similarity
Stage 3  : Refinement — merge overlap / deteksi hidden community
Stage 4  : Optimasi skalabilitas — free-node assignment + community merge
Stage 5  : Deteksi overlapping node (di luar Stage 1-4 pada paper asli,
           ditambahkan agar overlapping node benar-benar terbentuk)
"""

from .similarity import salton, jaccard, two_hop_neighbors, clustering_coeff, cn_score, unique_communities


# ══════════════════════════════════════════════════════════════════════════
# Stage 1 — Initialization & similarity computation
# ══════════════════════════════════════════════════════════════════════════

def algorithm1_initialize(G):
    """Proposed Method: hybrid 1-hop (Salton) + 2-hop (Jaccard) similarity."""
    node_to_comm = {v: {v} for v in G.nodes()}
    N1 = {v: set(G.neighbors(v)) for v in G.nodes()}
    N2 = {v: two_hop_neighbors(v, G) for v in G.nodes()}
    CC = {v: clustering_coeff(v, G) for v in G.nodes()}
    for u, v in G.edges():
        s1 = salton(N1[u], N1[v])
        s2 = jaccard(N2[u], N2[v])
        alpha = (CC[u] + CC[v]) / 2.0
        S = alpha * s1 + (1.0 - alpha) * s2
        G[u][v]['weight'] = S
    return G, node_to_comm


def algorithm1_initialize_original(G):
    """
    Original Method (Khawaja et al. 2025): pure 1-hop Salton/cosine
    similarity only — TANPA perhitungan 2-hop neighbor / adaptive alpha.
    Disertakan sebagai pembanding langsung terhadap Proposed Method.
    """
    node_to_comm = {v: {v} for v in G.nodes()}
    for u, v in G.edges():
        N_u = set(G.neighbors(u))
        N_v = set(G.neighbors(v))
        G[u][v]['weight'] = salton(N_u, N_v)
    return G, node_to_comm


# ══════════════════════════════════════════════════════════════════════════
# Stage 2 — Community formation berdasar edge similarity
# ══════════════════════════════════════════════════════════════════════════

def algorithm2_form_communities(G, node_to_comm, merge_threshold=None):
    threshold = merge_threshold if merge_threshold is not None else 0.0
    sorted_edges = sorted(G.edges(data=True),
                          key=lambda e: e[2].get('weight', 0), reverse=True)
    for u, v, data in sorted_edges:
        if data.get('weight', 0) <= threshold:
            break
        comm_u = node_to_comm[u]
        comm_v = node_to_comm[v]
        if comm_u is not comm_v:
            if len(comm_u) < len(comm_v):
                smaller, larger = comm_u, comm_v
            else:
                smaller, larger = comm_v, comm_u
            for node in smaller:
                node_to_comm[node] = larger
            larger.update(smaller)
    return node_to_comm


# ══════════════════════════════════════════════════════════════════════════
# Stage 3 — Refinement: merge overlap / deteksi hidden community
# ══════════════════════════════════════════════════════════════════════════

def algorithm3_refine(G, node_to_comm, threshold=0.3):
    unique_comms = unique_communities(node_to_comm)
    unique_comms.sort(key=len, reverse=True)
    absorbed = set()
    i = 0
    while i < len(unique_comms):
        ci = unique_comms[i]
        if id(ci) in absorbed:
            i += 1
            continue
        j = 0
        while j < i:
            cj = unique_comms[j]
            if id(cj) in absorbed or len(ci) == 0:
                j += 1
                continue
            O = ci & cj
            S = salton(ci, cj)
            if len(O) / len(ci) > threshold and S > threshold:
                cj.update(ci)
                for node in ci:
                    node_to_comm[node] = cj
                absorbed.add(id(ci))
                break
            j += 1
        if id(ci) not in absorbed and len(ci) == 2:
            best_s, best_target = 0.0, None
            for node in ci:
                for nbr in G.neighbors(node):
                    for cj in unique_comms:
                        if cj is not ci and id(cj) not in absorbed and nbr in cj:
                            s = salton(ci, cj)
                            if s > best_s:
                                best_s, best_target = s, cj
            if best_target is not None and best_s > threshold:
                best_target.update(ci)
                for node in ci:
                    node_to_comm[node] = best_target
                absorbed.add(id(ci))
        i += 1
    final_comms = [c for c in unique_comms if id(c) not in absorbed]
    return node_to_comm, final_comms


# ══════════════════════════════════════════════════════════════════════════
# Stage 4 — Optimasi skalabilitas (free-node assignment + community merge)
# ══════════════════════════════════════════════════════════════════════════

def stage4_optimize(G, node_to_comm, final_comms, scc_threshold=0.3):
    non_singleton = [c for c in final_comms if len(c) > 1]
    free_nodes = [n for n in G.nodes() if node_to_comm[n] == {n}]
    for vf in free_nodes:
        best_cn, best_comm = -1, None
        for comm in non_singleton:
            cn = cn_score(vf, comm, G)
            if cn > best_cn:
                best_cn, best_comm = cn, comm
        if best_comm is not None and best_cn > 0:
            best_comm.add(vf)
            node_to_comm[vf] = best_comm
    unique_comms = unique_communities(node_to_comm)
    unique_comms.sort(key=len, reverse=True)
    merged = set()
    for i, ci in enumerate(unique_comms):
        if id(ci) in merged:
            continue
        for cj in unique_comms[i + 1:]:
            if id(cj) in merged:
                continue
            if salton(ci, cj) > scc_threshold:
                ci.update(cj)
                for node in cj:
                    node_to_comm[node] = ci
                merged.add(id(cj))
    final_comms = [c for c in unique_comms if id(c) not in merged]
    return node_to_comm, final_comms


# ══════════════════════════════════════════════════════════════════════════
# Stage 5 — Deteksi overlapping node
# ══════════════════════════════════════════════════════════════════════════

def detect_overlapping_nodes(G, node_to_comm, final_comms, cn_ratio_threshold=0.2):
    """
    Setiap node dicek terhadap komunitas LAIN (di luar primary-nya) via
    rasio CN score. Jika rasio >= cn_ratio_threshold, node ditambahkan
    ke komunitas tsb -> membentuk struktur overlapping yang sesungguhnya.
    """
    node_memberships = {n: [node_to_comm[n]] for n in G.nodes()}
    for node in G.nodes():
        degree = G.degree(node)
        if degree == 0:
            continue
        primary_comm = node_to_comm[node]
        for comm in final_comms:
            if comm is primary_comm:
                continue
            cn = cn_score(node, comm, G)
            cn_ratio = cn / degree
            if cn_ratio >= cn_ratio_threshold:
                comm.add(node)
                node_memberships[node].append(comm)
    return node_memberships


# ══════════════════════════════════════════════════════════════════════════
# Pipeline lengkap
# ══════════════════════════════════════════════════════════════════════════

def detect_overlapping_communities(G, merge_threshold=None, refine_threshold=0.3,
                                    scc_threshold=0.3, cn_ratio_threshold=0.2):
    """Pipeline lengkap — Proposed Method (2-Level Neighborhood Similarity)."""
    G, node_to_comm = algorithm1_initialize(G)
    node_to_comm = algorithm2_form_communities(G, node_to_comm, merge_threshold)
    node_to_comm, fc = algorithm3_refine(G, node_to_comm, refine_threshold)
    node_to_comm, fc = stage4_optimize(G, node_to_comm, fc, scc_threshold)
    node_memberships = detect_overlapping_nodes(G, node_to_comm, fc, cn_ratio_threshold)
    return node_memberships, fc


def detect_overlapping_communities_original(G, merge_threshold=None, refine_threshold=0.3,
                                            scc_threshold=0.3, cn_ratio_threshold=0.2):
    """
    Pipeline lengkap — Original Method (Khawaja et al. 2025), murni
    Common-Neighbor 1-hop (Salton Index), TANPA 2-hop neighbor /
    adaptive alpha. Stage 2-5 identik dengan Proposed Method; hanya
    Stage 1 yang berbeda.
    """
    G, node_to_comm = algorithm1_initialize_original(G)
    node_to_comm = algorithm2_form_communities(G, node_to_comm, merge_threshold)
    node_to_comm, fc = algorithm3_refine(G, node_to_comm, refine_threshold)
    node_to_comm, fc = stage4_optimize(G, node_to_comm, fc, scc_threshold)
    node_memberships = detect_overlapping_nodes(G, node_to_comm, fc, cn_ratio_threshold)
    return node_memberships, fc


def build_node_memberships(G, final_comms):
    """
    Bangun node_memberships (node -> list komunitas) dari daftar komunitas
    apa pun, supaya fungsi evaluate() bisa dipakai untuk algoritma
    pembanding juga (bukan hanya Proposed/Original Method).
    """
    node_memberships = {n: [] for n in G.nodes()}
    for comm in final_comms:
        for n in comm:
            if n in node_memberships:
                node_memberships[n].append(comm)
    for n, comms in node_memberships.items():
        if not comms:
            node_memberships[n] = [{n}]
    return node_memberships
