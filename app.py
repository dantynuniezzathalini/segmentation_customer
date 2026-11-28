import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")
sns.set_theme(style="whitegrid", palette="Set2")

# variabel yang dipakai untuk clustering (sama dengan di notebook)
kolom_numerik = ["tenure", "MonthlyCharges", "TotalCharges"]
kolom_kategorik = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data
def siapkan_data(df):
    df = df.copy()
    # TotalCharges terbaca string, ubah ke numerik (spasi jadi NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    data = df[kolom_numerik + kolom_kategorik].copy()
    # NaN pada TotalCharges berasal dari pelanggan tenure 0, diisi 0
    data["TotalCharges"] = data["TotalCharges"].fillna(0)
    for kolom in kolom_kategorik:
        data[kolom] = data[kolom].astype(str)

    # numerik distandardisasi (z-score), kategorik dibiarkan apa adanya
    z = StandardScaler().fit_transform(data[kolom_numerik])
    data_model = pd.DataFrame(z, columns=kolom_numerik, index=data.index)
    for kolom in kolom_kategorik:
        data_model[kolom] = data[kolom].values

    return df, data_model


@st.cache_data(show_spinner=False)
def evaluasi_k(data_model, k_min, k_max):
    X = data_model.to_numpy(dtype=object)
    indeks_kategorik = [data_model.columns.get_loc(k) for k in kolom_kategorik]

    # silhouette dihitung pada sampel maksimal 1000 pelanggan
    sampel = data_model.sample(n=min(1000, len(data_model)), random_state=42).index
    posisi = data_model.index.get_indexer(sampel)

    num = data_model.loc[sampel, kolom_numerik].to_numpy(dtype=float)
    kat = data_model.loc[sampel, kolom_kategorik].apply(
        lambda s: pd.factorize(s)[0]
    ).to_numpy()

    # jarak campuran: euclidean kuadrat (numerik) + gamma x ketidakcocokan kategori
    jarak_num = euclidean_distances(num, squared=True)
    beda_kat = np.zeros_like(jarak_num)
    for j in range(kat.shape[1]):
        beda_kat += kat[:, j][:, None] != kat[:, j][None, :]

    hasil = []
    for k in range(k_min, k_max + 1):
        model = KPrototypes(n_clusters=k, init="Cao", n_init=5,
                            random_state=42, verbose=0)
        label = model.fit_predict(X, categorical=indeks_kategorik)

        jarak = jarak_num + model.gamma * beda_kat
        sil = silhouette_score(jarak, label[posisi], metric="precomputed")
        hasil.append({"K": k, "Cost": model.cost_, "Silhouette": sil})

    return pd.DataFrame(hasil)


@st.cache_data(show_spinner=False)
def clustering_final(data_model, k):
    X = data_model.to_numpy(dtype=object)
    indeks_kategorik = [data_model.columns.get_loc(c) for c in kolom_kategorik]

    model = KPrototypes(n_clusters=k, init="Cao", n_init=10,
                        random_state=42, verbose=0)
    label = model.fit_predict(X, categorical=indeks_kategorik)
    # label dimulai dari 1 biar enak dibaca
    return label + 1, model.cost_, model.gamma


# ---------------------------------------------------------------- data
st.title("Customer Segmentation dengan K-Prototypes")
st.caption("Segmentasi pelanggan telekomunikasi memakai data numerik dan kategorik sekaligus.")

st.sidebar.header("Pengaturan")
file_csv = st.sidebar.file_uploader("Upload file CSV", type="csv")
k_min, k_max = st.sidebar.slider("Rentang K yang dicoba", 2, 10, (2, 7))

if file_csv is not None:
    df_awal = pd.read_csv(file_csv)
elif os.path.exists("tugasdmv.csv"):
    df_awal = pd.read_csv("tugasdmv.csv")
else:
    st.info("Upload dulu file tugasdmv.csv lewat sidebar.")
    st.stop()

kurang = [k for k in kolom_numerik + kolom_kategorik if k not in df_awal.columns]
if kurang:
    st.error("Kolom berikut tidak ditemukan di data: " + ", ".join(kurang))
    st.stop()

df, data_model = siapkan_data(df_awal)
ada_churn = "Churn" in df.columns

st.session_state.setdefault("k_final", 3)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Data & EDA", "Menentukan K", "Profil Cluster", "Visualisasi"]
)

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{df.shape[0]:,}")
    c2.metric("Jumlah kolom", df.shape[1])
    c3.metric("Baris duplikat", int(df.duplicated().sum()))

    st.write("Lima belas data pertama")
    st.dataframe(df.head(15))

    kiri, kanan = st.columns(2)
    with kiri:
        st.write("Statistik deskriptif variabel numerik")
        st.dataframe(df[kolom_numerik].describe().T.round(2))
    with kanan:
        st.write("Missing value per kolom")
        missing = df.isnull().sum()
        st.dataframe(missing[missing > 0].rename("Jumlah").to_frame())
        st.caption("TotalCharges yang kosong diisi 0 saat clustering "
                   "(umumnya pelanggan dengan tenure 0).")

    st.subheader("Variabel numerik")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kolom in zip(axes, kolom_numerik):
        sns.histplot(data=df, x=kolom, kde=True, ax=ax, color="#2878B5")
        ax.set_title("Distribusi " + kolom)
    plt.tight_layout()
    tampil(fig)

    kiri, kanan = st.columns(2)
    with kiri:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(df[kolom_numerik].corr(), annot=True, cmap="Blues",
                    fmt=".2f", linewidths=0.5, ax=ax)
        ax.set_title("Korelasi antarvariabel numerik")
        plt.tight_layout()
        tampil(fig)
    with kanan:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Contract", y="tenure", ax=ax)
        ax.set_title("Tenure berdasarkan jenis kontrak")
        plt.tight_layout()
        tampil(fig)

    st.subheader("Variabel kategorik")
    pilih = st.selectbox("Pilih variabel", kolom_kategorik + (["Churn"] if ada_churn else []))
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x=pilih, order=df[pilih].value_counts().index,
                  ax=ax, color="#4C9F70")
    ax.set_title("Jumlah pelanggan berdasarkan " + pilih)
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    tampil(fig)

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write(
        "Setiap nilai K dicoba dengan K-Prototypes. Cost dipakai untuk melihat "
        "elbow, sedangkan silhouette dihitung dari jarak campuran pada sampel "
        "1.000 pelanggan."
    )

    if st.button("Jalankan evaluasi K"):
        with st.spinner("Menjalankan K-Prototypes, tunggu sebentar..."):
            hasil_k = evaluasi_k(data_model, k_min, k_max)
        st.session_state["hasil_k"] = hasil_k
        # K dengan silhouette tertinggi dijadikan K awal di tab berikutnya
        st.session_state["k_final"] = int(
            hasil_k.loc[hasil_k["Silhouette"].idxmax(), "K"]
        )

    if "hasil_k" in st.session_state:
        hasil_k = st.session_state["hasil_k"]
        st.dataframe(hasil_k.round(4), hide_index=True)

        kiri, kanan = st.columns(2)
        with kiri:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(hasil_k["K"], hasil_k["Cost"], marker="o", linewidth=2)
            ax.set_title("Elbow method - K-Prototypes")
            ax.set_xlabel("Jumlah cluster (K)")
            ax.set_ylabel("Cost")
            ax.set_xticks(hasil_k["K"])
            plt.tight_layout()
            tampil(fig)
        with kanan:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(hasil_k["K"], hasil_k["Silhouette"], marker="o",
                    linewidth=2, color="#E07A5F")
            ax.set_title("Silhouette score (jarak campuran)")
            ax.set_xlabel("Jumlah cluster (K)")
            ax.set_ylabel("Silhouette")
            ax.set_xticks(hasil_k["K"])
            plt.tight_layout()
            tampil(fig)

        k_terbaik = int(hasil_k.loc[hasil_k["Silhouette"].idxmax(), "K"])
        st.success(f"K dengan silhouette tertinggi: {k_terbaik}. "
                   "Cek juga elbow dan kemudahan interpretasi sebelum menentukan K final.")

# ---------------------------------------------------------------- tab 3
with tab3:
    k_final = int(st.number_input("Jumlah cluster (K final)", 2, 10, key="k_final"))

    with st.spinner("Membentuk cluster..."):
        label, cost, gamma = clustering_final(data_model, k_final)

    df_hasil = df.copy()
    df_hasil["Cluster"] = label

    c1, c2, c3 = st.columns(3)
    c1.metric("K", k_final)
    c2.metric("Cost", f"{cost:,.2f}")
    c3.metric("Gamma", f"{gamma:.4f}")

    st.subheader("Jumlah anggota cluster")
    ukuran = df_hasil["Cluster"].value_counts().sort_index()
    st.dataframe(pd.DataFrame({
        "Jumlah": ukuran,
        "Persen (%)": (ukuran / len(df_hasil) * 100).round(2),
    }))

    st.subheader("Profil numerik")
    kiri, kanan = st.columns(2)
    profil_mean = df_hasil.groupby("Cluster")[kolom_numerik].mean()
    profil_median = df_hasil.groupby("Cluster")[kolom_numerik].median()
    with kiri:
        st.write("Rata-rata")
        st.dataframe(profil_mean.round(2))
    with kanan:
        st.write("Median")
        st.dataframe(profil_median.round(2))

    st.subheader("Profil kategorik")
    st.write("Modus tiap variabel per cluster")
    modus = df_hasil.groupby("Cluster")[kolom_kategorik].agg(
        lambda x: x.astype(str).mode().iloc[0]
    )
    st.dataframe(modus)

    pilih_kat = st.selectbox("Lihat proporsi kategori (%)", kolom_kategorik,
                             key="pilih_proporsi")
    proporsi = pd.crosstab(
        df_hasil["Cluster"], df_hasil[pilih_kat].astype(str), normalize="index"
    ) * 100
    st.dataframe(proporsi.round(1))

    if ada_churn:
        st.subheader("Churn per cluster")
        kiri, kanan = st.columns(2)
        with kiri:
            st.write("Jumlah")
            st.dataframe(pd.crosstab(df_hasil["Cluster"], df_hasil["Churn"]))
        with kanan:
            st.write("Persentase (%)")
            persen_churn = pd.crosstab(
                df_hasil["Cluster"], df_hasil["Churn"], normalize="index"
            ) * 100
            st.dataframe(persen_churn.round(2))
        st.caption("Churn tidak ikut membentuk cluster, hanya dipakai untuk membaca profil segmen.")

    st.download_button(
        "Download hasil cluster (CSV)",
        df_hasil.to_csv(index=False).encode("utf-8"),
        file_name="hasil_customer_segmentation.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------- tab 4
with tab4:
    df_plot = df_hasil.assign(Cluster=df_hasil["Cluster"].astype(str))
    urutan = [str(i) for i in range(1, k_final + 1)]

    kiri, kanan = st.columns(2)
    with kiri:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(data=df_plot, x="tenure", y="MonthlyCharges",
                        hue="Cluster", hue_order=urutan, palette="Set2",
                        alpha=0.7, s=40, ax=ax)
        ax.set_title("Tenure vs Monthly Charges")
        ax.set_xlabel("Tenure (bulan)")
        plt.tight_layout()
        tampil(fig)
    with kanan:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x=urutan, y=ukuran.values, color="#4C9F70", ax=ax)
        ax.set_title("Jumlah pelanggan per cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah pelanggan")
        plt.tight_layout()
        tampil(fig)

    kiri, kanan = st.columns(2)
    with kiri:
        # rata-rata numerik per cluster dalam z-score supaya bisa dibandingkan
        profil_z = (profil_mean - df_hasil[kolom_numerik].mean()) / df_hasil[kolom_numerik].std()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(profil_z, annot=True, cmap="RdYlBu_r", center=0, fmt=".2f", ax=ax)
        ax.set_title("Profil numerik antarcluster (z-score)")
        plt.tight_layout()
        tampil(fig)
    with kanan:
        komposisi = pd.crosstab(
            df_hasil["Cluster"], df_hasil["Contract"], normalize="index"
        ) * 100
        fig, ax = plt.subplots(figsize=(7, 4))
        komposisi.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Komposisi jenis kontrak per cluster")
        ax.set_ylabel("Persentase (%)")
        ax.legend(title="Contract", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=0)
        plt.tight_layout()
        tampil(fig)

    if ada_churn:
        churn_yes = df_hasil.groupby("Cluster")["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=churn_yes.index.astype(str), y=churn_yes.values,
                    color="#E98973", ax=ax)
        ax.set_title("Churn rate per cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Churn rate (%)")
        plt.tight_layout()
        tampil(fig)
