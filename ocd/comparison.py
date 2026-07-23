"""
ocd.comparison
--------------
Algoritma OCD pembanding: baseline dari paper asal (CPM, Ego Networks,
DEMON) dan alternatif modern untuk OSLOM/DSCN (SLPA, ANGEL).

Catatan penting:
  OSLOM dan DSCN adalah baseline "state of the art" pada paper asal,
  namun TIDAK bisa disertakan di sini:
    - OSLOM  : membutuhkan binary C++ eksternal yang tidak tersedia
               melalui pip.
    - DSCN   : Deep Self-Coding Network, butuh training autoencoder
               khusus tanpa implementasi referensi publik.
  Sebagai gantinya, disediakan SLPA dan ANGEL — keduanya algoritma
  overlapping community detection modern yang sudah dipublikasikan
  dan sering dijadikan pembanding di literatur (tersedia via cdlib).
"""


def run_cpm(G, k=3):
    """Clique Percolation Method (baseline asli di paper) — via networkx."""
    from networkx.algorithms.community import k_clique_communities
    comms = list(k_clique_communities(G, k))
    return [set(c) for c in comms]


def run_ego_networks(G):
    """Ego Networks (baseline asli di paper) — via cdlib."""
    from cdlib import algorithms as cd_algo
    result = cd_algo.ego_networks(G, level=1)
    return [set(c) for c in result.communities]


def run_demon(G, epsilon=0.25, min_com_size=3):
    """DEMON — mirip semangat 'Core Expansion' (voting lokal antar node)."""
    from cdlib import algorithms as cd_algo
    result = cd_algo.demon(G, epsilon=epsilon, min_com_size=min_com_size)
    return [set(c) for c in result.communities]


def run_slpa(G, t=21, r=0.1):
    """SLPA (Speaker-Listener Label Propagation) — alternatif modern OSLOM."""
    from cdlib import algorithms as cd_algo
    result = cd_algo.slpa(G, t=t, r=r)
    return [set(c) for c in result.communities]


def run_angel(G, threshold=0.25, min_community_size=3):
    """ANGEL — alternatif modern OSLOM, lebih presisi & lebih cepat."""
    from cdlib import algorithms as cd_algo
    result = cd_algo.angel(G, threshold=threshold,
                          min_community_size=min_community_size)
    return [set(c) for c in result.communities]


ALGORITHMS = {
    "Proposed Method (2-Level Neighborhood Similarity)": "proposed",
    "Original Method (Common-Neighbor 1-hop, Khawaja et al. 2025)": "original",
    "CPM — Clique Percolation Method (baseline paper)": "cpm",
    "Ego Networks (baseline paper)": "ego",
    "DEMON (mirip Core Expansion, baseline paper)": "demon",
    "SLPA (alternatif modern OSLOM)": "slpa",
    "ANGEL (alternatif modern OSLOM)": "angel",
}
