# Overlapping Community Detection — Streamlit App

Aplikasi interaktif untuk deteksi overlapping community pada graf jaringan,
dikembangkan berdasarkan metode Common-Neighbor Based Overlapping Community
Detection (Khawaja et al., 2025), dengan ekstensi **2-Level Neighborhood
Similarity** (hybrid 1-hop Salton + 2-hop Jaccard + adaptive clustering
coefficient weighting).

## Fitur

- **Pemilihan dataset**: Karate Club, Les Miserables, Davis Southern Women,
  Florentine Families, atau upload edge list sendiri.
- **7 algoritma OCD** untuk dibandingkan:
  - Proposed Method (2-Level Neighborhood Similarity)
  - Original Method (Common-Neighbor 1-hop, sesuai paper asal)
  - CPM (Clique Percolation Method)
  - Ego Networks
  - DEMON
  - SLPA
  - ANGEL
- **5 metrik evaluasi**: Modularity (Q), Overlapping Modularity (EQ, Shen et
  al. 2009), Coverage, NMI, F1-score.
- **Visualisasi graf**: node overlapping digambar sebagai pie-chart
  (kombinasi warna per komunitas, bukan warna campuran), wilayah komunitas
  memakai convex hull.

## Instalasi

```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

## Catatan

- **OSLOM** dan **DSCN** (baseline *state-of-the-art* pada paper asal) tidak
  disertakan karena OSLOM membutuhkan binary C++ eksternal dan DSCN
  membutuhkan training deep autoencoder tanpa implementasi referensi publik.
  SLPA dan ANGEL disediakan sebagai alternatif modern yang setara secara
  konsep.
- CPM, DEMON, dan ANGEL tidak dapat berjalan pada graf bipartit murni
  (contoh: Davis Southern Women) karena algoritma-algoritma ini bergantung
  pada struktur triangle/clique yang secara matematis tidak ada di graf
  bipartit.

## Referensi

Khawaja, F. R., Zhang, Z., & Ullah, A. (2025). Common-neighbor based
overlapping community detection in complex networks. *Social Network
Analysis and Mining*, 15(61). https://doi.org/10.1007/s13278-025-01480-5
