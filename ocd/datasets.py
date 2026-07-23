"""
ocd.datasets
------------
Loader untuk dataset built-in (Karate Club, Les Miserables, Davis
Southern Women, Florentine Families) dan edge list custom.

Setiap loader mengembalikan tuple (G, ground_truth), dimana
ground_truth berupa list of set komunitas, atau None jika dataset
tidak memiliki ground truth.
"""

import networkx as nx


def load_karate_club():
    G = nx.karate_club_graph()
    clubs = nx.get_node_attributes(G, 'club')
    gt_labels = list({label for label in clubs.values()})
    ground_truth = [{n for n, label in clubs.items() if label == lbl}
                    for lbl in gt_labels]
    return G, ground_truth


def load_les_miserables():
    return nx.les_miserables_graph(), None


def load_davis_southern_women():
    return nx.davis_southern_women_graph(), None


def load_florentine_families():
    return nx.florentine_families_graph(), None


DATASETS = {
    "Karate Club (34 nodes, ada ground truth)": load_karate_club,
    "Les Miserables (77 nodes)": load_les_miserables,
    "Davis Southern Women (32 nodes)": load_davis_southern_women,
    "Florentine Families (15 nodes)": load_florentine_families,
}


def load_custom_edgelist(uploaded_file):
    """Muat graf dari file edge list yang diupload user (format: 'node1 node2' per baris)."""
    content = uploaded_file.getvalue().decode("utf-8")
    G = nx.parse_edgelist(content.splitlines(), nodetype=str)
    return G, None
