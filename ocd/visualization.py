"""
ocd.visualization
------------------
Visualisasi graf hasil deteksi komunitas:
  - Node non-overlapping: warna solid sesuai komunitas
  - Node overlapping: pie-wedge (kombinasi warna komunitas berdampingan,
    BUKAN dicampur/blend)
  - Wilayah komunitas: convex hull (fallback ke circle/ellipse untuk
    kasus < 3 titik atau collinear)
"""

import math

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np


def _polygon_with_padding(points: np.ndarray, pad_ratio: float = 0.25) -> np.ndarray:
    """
    Hitung convex hull dari sekumpulan titik lalu perbesar (pad) menjauhi
    centroid supaya boundary tidak terlalu mepet ke node.
    """
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    hull_pts = points[hull.vertices]
    centroid = hull_pts.mean(axis=0)
    padded = centroid + (hull_pts - centroid) * (1.0 + pad_ratio)
    return padded


def _draw_community_region(ax, members: list, pos: dict, color, pad_ratio: float = 0.25):
    """
    Gambar wilayah komunitas menggunakan convex hull (bentuk lebih presisi
    mengikuti sebaran node asli, mengurangi ambiguitas dibanding ellipse
    generik). Fallback ke lingkaran kecil jika anggota < 3 atau collinear.
    """
    pts = np.array([pos[n] for n in members if n in pos])
    if len(pts) < 3:
        cx, cy = pts.mean(axis=0)
        r = 0.12 if len(pts) == 1 else np.linalg.norm(pts[0] - pts[1]) / 2 + 0.08
        ax.add_patch(mpatches.Circle((cx, cy), r, linewidth=1.5, linestyle='--',
                                     edgecolor=color, facecolor=(*color[:3], 0.06),
                                     zorder=1))
        return

    try:
        padded = _polygon_with_padding(pts, pad_ratio)
        ax.add_patch(mpatches.Polygon(padded, closed=True, linewidth=1.6,
                                      linestyle='--', edgecolor=color,
                                      facecolor=(*color[:3], 0.07), zorder=1))
    except Exception:
        cx, cy = pts.mean(axis=0)
        rx = (pts[:, 0].max() - pts[:, 0].min()) / 2 + 0.1
        ry = (pts[:, 1].max() - pts[:, 1].min()) / 2 + 0.1
        ax.add_patch(mpatches.Ellipse((cx, cy), 2 * rx, 2 * ry, linewidth=1.5,
                                      linestyle='--', edgecolor=color,
                                      facecolor=(*color[:3], 0.06), zorder=1))


def _draw_pie_node(ax, x, y, radius, colors, label=None, label_color='white'):
    """
    Gambar satu node sebagai pie chart: tiap wedge = satu komunitas yang
    diikuti node ini, dengan warna komunitas MASING-MASING (kombinasi warna
    berdampingan, BUKAN dicampur/blend). Cincin putih di luar menandakan
    node ini adalah overlapping node.
    """
    k = len(colors)
    angle_step = 360.0 / k
    for i, color in enumerate(colors):
        theta1 = 90 + i * angle_step
        theta2 = 90 + (i + 1) * angle_step
        ax.add_patch(mpatches.Wedge((x, y), radius, theta1, theta2,
                                    facecolor=color, edgecolor='black',
                                    linewidth=0.4, zorder=6))
    ax.add_patch(mpatches.Circle((x, y), radius, fill=False,
                                 edgecolor='white', linewidth=2.0, zorder=7))
    if label is not None:
        ax.text(x, y, label, fontsize=6, fontweight='bold', color=label_color,
               ha='center', va='center', zorder=8)


def plot_communities(G, node_memberships, final_comms):
    """
    Render figure matplotlib berisi graf dengan pewarnaan komunitas,
    pie-wedge untuk overlapping node, dan convex hull wilayah komunitas.
    """
    unique_comms = sorted(final_comms, key=len, reverse=True)
    n_comms = len(unique_comms)

    cmap = matplotlib.colormaps["tab20"].resampled(max(n_comms, 2))
    comm_color = {id(c): cmap(i / max(n_comms - 1, 1)) for i, c in enumerate(unique_comms)}

    overlapping = {n for n, comms in node_memberships.items() if len(comms) > 1}

    pos = nx.spring_layout(G, seed=42, k=2.0 / math.sqrt(max(G.number_of_nodes(), 1)))

    xs_all = [p[0] for p in pos.values()]
    ys_all = [p[1] for p in pos.values()]
    scale = max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all), 1e-6)
    radius_regular = 0.028 * scale
    radius_overlap = 0.040 * scale

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    ax.axis('off')
    ax.set_aspect('equal')

    # Wilayah komunitas (convex hull, digambar paling belakang)
    for comm in unique_comms:
        members = [n for n in comm if n in pos]
        if len(members) < 1:
            continue
        rgba = comm_color[id(comm)]
        _draw_community_region(ax, members, pos, rgba)

    # Edges
    edge_list = list(G.edges())
    raw_weights = [G[u][v].get('weight', 0) for u, v in edge_list]
    max_w = max(raw_weights) if raw_weights else 1.0
    for (u, v), w in zip(edge_list, raw_weights):
        norm = w / max_w
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], ax=ax,
                               width=0.4 + 2.2 * norm, alpha=0.15 + 0.5 * norm,
                               edge_color='#aaaaaa')

    # Node non-overlapping: warna solid sesuai komunitasnya
    for comm in unique_comms:
        regular = [n for n in comm if n not in overlapping]
        if not regular:
            continue
        rgba = comm_color[id(comm)]
        nx.draw_networkx_nodes(G, pos, nodelist=regular, ax=ax,
                               node_color=[rgba] * len(regular),
                               node_size=260, linewidths=1.2, edgecolors='white')

    # Node overlapping: pie-wedge kombinasi warna komunitas (bukan blend)
    show_labels = G.number_of_nodes() <= 60
    for node in overlapping:
        node_comms = [c for c in unique_comms if node in c]
        colors = [comm_color[id(c)] for c in node_comms]
        x, y = pos[node]
        _draw_pie_node(ax, x, y, radius_overlap, colors,
                      label=str(node) if show_labels else None)

    # Label untuk node non-overlapping
    if show_labels:
        regular_nodes = [n for n in G.nodes() if n not in overlapping]
        nx.draw_networkx_labels(G, pos, ax=ax,
                                labels={n: n for n in regular_nodes},
                                font_size=6, font_color='white',
                                font_weight='bold')

    # Legend
    handles = [mpatches.Patch(color=comm_color[id(c)], label=f"Community {i}")
               for i, c in enumerate(unique_comms)]
    handles.append(mpatches.Patch(facecolor='none', edgecolor='white',
                                  linewidth=2, label="Overlapping node (pie = gabungan warna)"))
    ax.legend(handles=handles, loc='lower left', fontsize=7,
             framealpha=0.75, facecolor='#1a1a2e', labelcolor='white')

    plt.tight_layout()
    return fig
