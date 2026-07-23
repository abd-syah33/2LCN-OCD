"""
Streamlit App — Common-Neighbor Based Overlapping Community Detection
------------------------------------------------------------------------
Jalankan dengan:  streamlit run app.py

Instalasi dependency:
  pip install -r requirements.txt

Struktur kode:
  Seluruh logika algoritma, evaluasi, dataset, dan visualisasi ada di
  package `ocd/`. File ini HANYA berisi UI Streamlit (sidebar, main
  panel, wiring antar komponen).
"""

import streamlit as st

from ocd import (
    DATASETS,
    ALGORITHMS,
    load_custom_edgelist,
    detect_overlapping_communities,
    detect_overlapping_communities_original,
    build_node_memberships,
    run_cpm,
    run_ego_networks,
    run_demon,
    run_slpa,
    run_angel,
    evaluate,
    plot_communities,
)


# ══════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Overlapping Community Detection",
                   layout="wide", page_icon="🕸️")

st.title("🕸️ Overlapping Community Detection")
st.caption("Common-Neighbor Based Method dengan 2-Level Neighborhood Similarity")


# ══════════════════════════════════════════════════════════════════════════
# Sidebar — 1) Pilih Dataset
# ══════════════════════════════════════════════════════════════════════════

st.sidebar.header("1️⃣ Pilih Dataset")
dataset_option = st.sidebar.selectbox(
    "Dataset",
    list(DATASETS.keys()) + ["Upload edge list sendiri"]
)

if dataset_option == "Upload edge list sendiri":
    uploaded_file = st.sidebar.file_uploader(
        "Upload file edge list (.txt/.csv, format: 'node1 node2' per baris)",
        type=["txt", "csv"]
    )
    if uploaded_file is not None:
        G, ground_truth = load_custom_edgelist(uploaded_file)
    else:
        st.sidebar.info("Silakan upload file terlebih dahulu.")
        st.stop()
else:
    G, ground_truth = DATASETS[dataset_option]()

st.sidebar.success(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
if ground_truth is not None:
    st.sidebar.caption(f"Ground truth: {len(ground_truth)} komunitas "
                       f"({', '.join(str(len(g)) for g in ground_truth)} nodes)")
else:
    st.sidebar.caption("Dataset ini tidak memiliki ground truth (NMI & F1 = N/A)")


# ══════════════════════════════════════════════════════════════════════════
# Sidebar — 2) Pilih Algoritma
# ══════════════════════════════════════════════════════════════════════════

st.sidebar.header("2️⃣ Pilih Algoritma")
algo_option = st.sidebar.selectbox("Algoritma OCD", list(ALGORITHMS.keys()))
algo_key = ALGORITHMS[algo_option]

if algo_key in ("slpa", "angel"):
    st.sidebar.caption(
        "ℹ️ OSLOM & DSCN (baseline SOTA di paper asal) tidak dapat "
        "dijalankan di sini — OSLOM butuh binary C++ eksternal, DSCN "
        "butuh training deep autoencoder tanpa implementasi referensi "
        "publik. SLPA/ANGEL disediakan sebagai alternatif modern yang "
        "setara secara konsep (label propagation & local expansion)."
    )


# ══════════════════════════════════════════════════════════════════════════
# Sidebar — 3) Parameter (khusus per-algoritma)
# ══════════════════════════════════════════════════════════════════════════

st.sidebar.header("3️⃣ Parameter Algoritma")

if algo_key == "proposed":
    merge_threshold = st.sidebar.slider(
        "merge_threshold (Stage 2)", 0.0, 1.0, 0.25, 0.05
    )
    refine_threshold = st.sidebar.slider(
        "refine_threshold (δ, Stage 3)", 0.0, 1.0, 0.30, 0.05
    )
    scc_threshold = st.sidebar.slider(
        "scc_threshold (Stage 4)", 0.0, 1.0, 0.30, 0.05
    )
    cn_ratio_threshold = st.sidebar.slider(
        "cn_ratio_threshold (Stage 5)", 0.0, 1.0, 0.20, 0.05
    )

elif algo_key == "original":
    st.sidebar.caption(
        "Stage 2-5 identik dengan Proposed Method; hanya Stage 1 yang "
        "berbeda (Salton Index 1-hop saja, tanpa 2-hop/adaptive alpha)."
    )
    merge_threshold_orig = st.sidebar.slider(
        "merge_threshold (Stage 2)", 0.0, 1.0, 0.25, 0.05
    )
    refine_threshold_orig = st.sidebar.slider(
        "refine_threshold (δ, Stage 3)", 0.0, 1.0, 0.30, 0.05
    )
    scc_threshold_orig = st.sidebar.slider(
        "scc_threshold (Stage 4)", 0.0, 1.0, 0.30, 0.05
    )
    cn_ratio_threshold_orig = st.sidebar.slider(
        "cn_ratio_threshold (Stage 5)", 0.0, 1.0, 0.20, 0.05
    )

elif algo_key == "cpm":
    cpm_k = st.sidebar.slider("k (ukuran clique minimum)", 3, 6, 3, 1)

elif algo_key == "ego":
    st.sidebar.caption("Ego Networks tidak memiliki parameter yang dapat diatur.")

elif algo_key == "demon":
    demon_epsilon = st.sidebar.slider("epsilon (merging threshold)", 0.0, 1.0, 0.25, 0.05)
    demon_min_size = st.sidebar.slider("min_com_size", 1, 10, 3, 1)

elif algo_key == "slpa":
    slpa_t = st.sidebar.slider("t (jumlah iterasi)", 5, 50, 21, 5)
    slpa_r = st.sidebar.slider("r (threshold pelabelan)", 0.0, 1.0, 0.10, 0.05)

elif algo_key == "angel":
    angel_threshold = st.sidebar.slider("threshold (merging)", 0.0, 1.0, 0.25, 0.05)
    angel_min_size = st.sidebar.slider("min_community_size", 1, 10, 3, 1)

show_graph = st.sidebar.checkbox("Tampilkan visualisasi graf", value=True)

run_button = st.sidebar.button("🚀 Jalankan Deteksi", type="primary", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# Main panel
# ══════════════════════════════════════════════════════════════════════════

if run_button:
    with st.spinner(f"Menjalankan {algo_option}..."):
        try:
            if algo_key == "proposed":
                node_memberships, final_comms = detect_overlapping_communities(
                    G,
                    merge_threshold=merge_threshold,
                    refine_threshold=refine_threshold,
                    scc_threshold=scc_threshold,
                    cn_ratio_threshold=cn_ratio_threshold,
                )
            elif algo_key == "original":
                node_memberships, final_comms = detect_overlapping_communities_original(
                    G,
                    merge_threshold=merge_threshold_orig,
                    refine_threshold=refine_threshold_orig,
                    scc_threshold=scc_threshold_orig,
                    cn_ratio_threshold=cn_ratio_threshold_orig,
                )
            elif algo_key == "cpm":
                final_comms = run_cpm(G, k=cpm_k)
                node_memberships = build_node_memberships(G, final_comms)
            elif algo_key == "ego":
                final_comms = run_ego_networks(G)
                node_memberships = build_node_memberships(G, final_comms)
            elif algo_key == "demon":
                final_comms = run_demon(G, epsilon=demon_epsilon, min_com_size=demon_min_size)
                node_memberships = build_node_memberships(G, final_comms)
            elif algo_key == "slpa":
                final_comms = run_slpa(G, t=slpa_t, r=slpa_r)
                node_memberships = build_node_memberships(G, final_comms)
            elif algo_key == "angel":
                final_comms = run_angel(G, threshold=angel_threshold,
                                        min_community_size=angel_min_size)
                node_memberships = build_node_memberships(G, final_comms)

            if not final_comms:
                st.error("Algoritma tidak menghasilkan komunitas apa pun dengan "
                        "parameter ini. Coba ubah parameter (mis. turunkan threshold).")
                st.stop()

            metrics = evaluate(G, final_comms, node_memberships, ground_truth=ground_truth)

        except Exception as e:
            st.error(f"Terjadi error saat menjalankan {algo_option}: {e}")
            st.stop()

    overlapping_nodes = {n for n, comms in node_memberships.items() if len(comms) > 1}

    st.success(f"Algoritma yang digunakan: **{algo_option}**")

    # ── Metrik evaluasi ───────────────────────────────────────────────────────
    st.subheader("📊 Evaluasi")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Modularity (Q)", f"{metrics['modularity']:.4f}",
                help="Standard Newman-Girvan modularity — setiap overlapping "
                     "node diproyeksikan ke SATU komunitas utama (CN score tertinggi).")
    col2.metric("Overlapping Modularity (EQ)", f"{metrics['overlapping_modularity']:.4f}",
                help="Generalized modularity untuk overlapping community (Shen et al. 2009). "
                     "Memperhitungkan penuh multi-membership node (O_i, O_j).")
    col3.metric("Coverage", f"{metrics['coverage']:.4f}")
    col4.metric("NMI", f"{metrics['nmi']:.4f}" if metrics['nmi'] is not None else "N/A")
    col5.metric("F1-score", f"{metrics['f1']:.4f}" if metrics['f1'] is not None else "N/A")

    st.divider()

    # ── Layout dua kolom: komunitas & graf ───────────────────────────────────
    left, right = st.columns([1, 1] if show_graph else [1, 0.001])

    with left:
        st.subheader(f"🗂️ Komunitas Terdeteksi ({len(final_comms)})")
        sorted_comms = sorted(final_comms, key=len, reverse=True)
        for i, comm in enumerate(sorted_comms):
            with st.expander(f"Community {i} — {len(comm)} nodes"):
                st.write(sorted(comm, key=str))

        st.subheader(f"🔴 Overlapping Nodes ({len(overlapping_nodes)})")
        if overlapping_nodes:
            rows = []
            for n in sorted(overlapping_nodes, key=str):
                comm_ids = [i for i, c in enumerate(sorted_comms) if n in c]
                rows.append({"Node": n, "Komunitas": comm_ids})
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada overlapping node dengan parameter/algoritma saat ini.")

    if show_graph:
        with right:
            st.subheader("🕸️ Visualisasi Graf")
            fig = plot_communities(G, node_memberships, final_comms)
            st.pyplot(fig, use_container_width=True)

else:
    st.info("👈 Atur dataset, algoritma & parameter di sidebar, "
            "lalu klik **Jalankan Deteksi**.")
