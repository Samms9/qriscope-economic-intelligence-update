"""
Qriscope - Sistem Analisis Intelijen Ekonomi
Tren Penggunaan QRIS dan Perkembangan Transaksi Pembayaran Digital di Indonesia

Jalankan:  streamlit run app.py
"""
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Qriscope", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ DESAIN
INK, RED, BLUE, PAPER = "#12172B", "#E31B3F", "#2B3A8C", "#F5F6FA"
SHORT = {
    "QRIS Bank / E-Wallet": "QRIS",
    "ShopeePay / GoPay / OVO / DANA": "Dompet Digital",
    "Paylater / Cicilan Digital": "Paylater",
    "Virtual Account Bank": "Virtual Account",
    "Cash on Delivery / COD": "COD (tunai)",
}
PAY = {"QRIS": RED, "Dompet Digital": BLUE, "Paylater": "#8E9BE8", "Virtual Account": "#AEB5C9", "COD (tunai)": "#D3D8E4"}
SERIES = {"transaksi": INK, "qris": RED, "pangsa_qris": RED, "pangsa_nilai_qris": "#8E9BE8"}
CHURN = {"Rendah": "#C3C9D9", "Sedang": "#8E9BE8", "Tinggi": "#F2A93B", "Kritis": "#B4531A"}

pio.templates["qriscope"] = go.layout.Template(layout=dict(
    font=dict(family="DM Sans, sans-serif", color=INK, size=13),
    title=dict(font=dict(family="Bricolage Grotesque, DM Sans, sans-serif", size=17), x=0, xanchor="left", y=0.97, yanchor="top"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BLUE, RED, "#8E9BE8", "#F2A93B", "#2FA38A", "#AEB5C9", INK],
    xaxis=dict(gridcolor="#E6E9F2", zeroline=False, linecolor="#D3D8E4", title=dict(text="")),
    yaxis=dict(gridcolor="#E6E9F2", zeroline=False, title=dict(text="")),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=dict(text="")),
    margin=dict(l=8, r=16, t=92, b=12),
    hoverlabel=dict(bgcolor=INK, font=dict(color="white", family="DM Sans, sans-serif")),
))
px.defaults.template = "qriscope"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F5F6FA; color: #12172B; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3, h4 { font-family: 'Bricolage Grotesque', 'DM Sans', sans-serif !important; letter-spacing: -0.02em; color: #12172B; }
h3 { font-size: 1.35rem !important; margin-top: 1.4rem !important; }

/* sidebar */
section[data-testid="stSidebar"] { background: #12172B; border-right: none; }
section[data-testid="stSidebar"] * { color: #E7EAF5; }
section[data-testid="stSidebar"] h1 { font-size: 1.6rem; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: #8E96B5 !important; }
section[data-testid="stSidebar"] hr { border-color: #262D4D; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] label[data-baseweb="radio"] {
    padding: 9px 14px; border-radius: 10px; border-left: 3px solid transparent; width: 100%; margin: 0; }
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background: #1B2242; }
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
    background: #1F2750; border-left-color: #E31B3F; }
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p { font-weight: 700; color: #fff; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"] { background: #1B2242 !important; border-color: #2A3260 !important; }

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: #E31B3F !important; border: none !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * { color: #fff !important; }
section[data-testid="stSidebar"] [role="radiogroup"] { width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] > label { width: 100% !important; box-sizing: border-box; }

/* hero */
.hero { position: relative; overflow: hidden; border-radius: 20px; padding: 34px 40px; margin-bottom: 26px;
        background: #12172B; color: #fff; }
.hero::after { content: ""; position: absolute; right: 0; top: 0; bottom: 0; width: 360px; opacity: .6;
    background: repeating-conic-gradient(#E31B3F 0 25%, transparent 0 50%) 0 0 / 30px 30px;
    -webkit-mask: linear-gradient(90deg, transparent, #000); mask: linear-gradient(90deg, transparent, #000); }
.hero > * { position: relative; z-index: 1; }
.hero h1 { color: #fff !important; font-size: 3rem; margin: 0 0 6px 0; padding: 0; line-height: 1.05; }
.hero p { color: #B9C0DC; margin: 0; max-width: 640px; font-size: 1.02rem; line-height: 1.5; }
.hero .meta { margin-top: 18px; display: flex; gap: 10px; flex-wrap: wrap; }
.hero .chip { background: #1F2750; border: 1px solid #2E3768; color: #DDE2F5; border-radius: 999px;
              padding: 5px 14px; font-size: .86rem; }
.hero .chip b { color: #fff; }

/* kpi */
.kpi { background: #fff; border: 1px solid #E6E9F2; border-radius: 16px; padding: 18px 20px; height: 100%; }
.kpi.accent { background: #E31B3F; border-color: #E31B3F; color: #fff; }
.kpi .lbl { font-size: .86rem; color: #5B6385; }
.kpi.accent .lbl { color: #FFD7DE; }
.kpi .val { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 2rem; letter-spacing: -0.03em;
            line-height: 1.15; margin-top: 4px; }
.kpi .sub { font-size: .8rem; color: #8A92B0; margin-top: 4px; }
.kpi.accent .sub { color: #FFD7DE; }

/* konten */
[data-testid="stPlotlyChart"] { overflow: hidden; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: #fff; border: 1px solid #E6E9F2; border-radius: 16px; padding: 8px; }
[data-testid="stAlert"] { border-radius: 12px; border: none; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 999px; padding: 6px 18px; background: #E9ECF6; }
.stTabs [aria-selected="true"] { background: #12172B; }
.stTabs [aria-selected="true"] p { color: #fff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stDownloadButton button { border-radius: 10px; border: 1px solid #12172B; }
</style>
""", unsafe_allow_html=True)


from streamlit.delta_generator import DeltaGenerator

_orig_plotly_chart = DeltaGenerator.plotly_chart


def _plotly_chart(self, fig, *args, **kwargs):
    fig.update_xaxes(title_text=None, automargin=True)
    fig.update_yaxes(title_text=None, automargin=True)
    if fig.layout.height is None:
        fig.update_layout(height=420)
    return _orig_plotly_chart(self, fig, *args, **kwargs)


DeltaGenerator.plotly_chart = _plotly_chart


def lg(fig):
    """Legenda di bawah grafik (untuk pie)."""
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5))
    return fig


def nl(fig):
    fig.update_layout(showlegend=False)
    return fig


def kpi(label, value, sub="", accent=False):
    st.markdown(f"<div class='kpi{' accent' if accent else ''}'><div class='lbl'>{label}</div>"
                f"<div class='val'>{value}</div><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


QRIS = "QRIS"


# ------------------------------------------------------------------ DATA
@st.cache_data(show_spinner="Memuat data...")
def load_data(uploaded) -> pd.DataFrame:
    if uploaded.name.lower().endswith(".zip"):
        with zipfile.ZipFile(uploaded) as z:
            name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
            df = pd.read_csv(z.open(name))
    else:
        df = pd.read_csv(uploaded)

    df["metode_pembayaran"] = df["metode_pembayaran"].replace(SHORT)
    df["timestamp_transaksi"] = pd.to_datetime(df["timestamp_transaksi"])
    df["bulan"] = df["timestamp_transaksi"].dt.to_period("M").dt.to_timestamp()
    df["kuartal"] = df["timestamp_transaksi"].dt.to_period("Q").astype(str)
    df["tahun"] = df["timestamp_transaksi"].dt.year
    df["is_qris"] = (df["metode_pembayaran"] == QRIS).astype(int)
    df["repeat"] = (df["status_repeat_order"] == "Ya").astype(int)
    df["terlambat"] = (df["status_keterlambatan_pengiriman"] != "Tepat Waktu").astype(int)
    df["kelompok_usia"] = pd.cut(
        df["usia_pembeli"], [17, 25, 35, 45, 60], labels=["18-25", "26-35", "36-45", "46-60"]
    ).astype(str)
    return df


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def rp(x):
    if abs(x) >= 1e9:
        return f"Rp {x / 1e9:.2f} M"
    if abs(x) >= 1e6:
        return f"Rp {x / 1e6:.1f} jt"
    return f"Rp {x:,.0f}"


def chi_test(df, col):
    ct = pd.crosstab(df[col], df["is_qris"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan
    chi2, p, _, _ = chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return p, v


@st.cache_data(show_spinner=False)
def auc_qris(d: pd.DataFrame) -> float:
    num = ["usia_pembeli", "nilai_transaksi_netto_idr", "diskon_voucher_platform_idr", "ongkos_kirim_riil_idr",
           "durasi_pengiriman_hari", "rating_produk", "indeks_sensitivitas_ongkir", "skor_loyalitas_pelanggan"]
    cat = ["platform_ecommerce", "kategori_produk", "wilayah_pengiriman", "gender_pembeli"]
    X = pd.get_dummies(d[num + cat], columns=cat, drop_first=True).astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, d["is_qris"], test_size=0.25, random_state=42, stratify=d["is_qris"])
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return roc_auc_score(yte, m.predict_proba(sc.transform(Xte))[:, 1])


def signif_text(p):
    if np.isnan(p):
        return "tidak dapat diuji"
    return "signifikan (p < 0,05)" if p < 0.05 else "tidak signifikan (p ≥ 0,05)"


# ------------------------------------------------------------------ SIDEBAR
st.sidebar.title("Qriscope")
st.sidebar.caption("Analisis Intelijen Ekonomi: Tren QRIS & Transaksi Pembayaran Digital · Kelompok 7 · F7A5")

up = st.sidebar.file_uploader("Unggah dataset (CSV/ZIP)", type=["csv", "zip"])
if up is None:
    st.markdown("""
<div class="hero">
  <h1>Qriscope</h1>
  <p>Analisis Intelijen Ekonomi terhadap Tren Penggunaan QRIS dan Perkembangan Transaksi Pembayaran Digital di Indonesia</p>
</div>
""", unsafe_allow_html=True)
    st.info("Silakan unggah dataset (CSV/ZIP) lewat sidebar di sebelah kiri untuk menampilkan hasil analisis.")
    st.stop()

df_all = load_data(up)
if df_all.empty:
    st.error("Dataset yang diunggah kosong. Unggah file lain.")
    st.stop()

halaman = st.sidebar.radio(
    "Menu",
    ["Ringkasan Eksekutif", "Tren QRIS", "Segmentasi Pengguna", "Geografi",
     "Perilaku & Loyalitas", "Model & Klaster", "Insight & Rekomendasi",
     "Decision Support (WSM)", "Kualitas Data", "Data Explorer"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filter")
tmin, tmax = df_all["timestamp_transaksi"].min().date(), df_all["timestamp_transaksi"].max().date()
rentang = st.sidebar.date_input("Periode", (tmin, tmax), min_value=tmin, max_value=tmax)
platform = st.sidebar.multiselect("Platform", sorted(df_all["platform_ecommerce"].unique()))
kategori = st.sidebar.multiselect("Kategori produk", sorted(df_all["kategori_produk"].unique()))

df = df_all.copy()
if isinstance(rentang, tuple) and len(rentang) == 2:
    df = df[(df["timestamp_transaksi"].dt.date >= rentang[0]) & (df["timestamp_transaksi"].dt.date <= rentang[1])]
if platform:
    df = df[df["platform_ecommerce"].isin(platform)]
if kategori:
    df = df[df["kategori_produk"].isin(kategori)]

if len(df) < 50:
    st.warning("Data hasil filter terlalu sedikit (<50 transaksi). Longgarkan filter.")
    st.stop()

q = df[df["is_qris"] == 1]
st.sidebar.caption(f"{len(df):,} transaksi terpilih dari {len(df_all):,}")

st.markdown(f"""
<div class="hero">
  <h1>Qriscope</h1>
  <p>Analisis Intelijen Ekonomi terhadap Tren Penggunaan QRIS dan Perkembangan Transaksi Pembayaran Digital di Indonesia</p>
  <div class="meta">
    <span class="chip"><b>{len(df):,}</b> transaksi</span>
    <span class="chip"><b>{df['timestamp_transaksi'].min():%d %b %Y}</b> sampai <b>{df['timestamp_transaksi'].max():%d %b %Y}</b></span>
    <span class="chip"><b>{df['provinsi_pembeli'].nunique()}</b> provinsi pembeli</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ 1. RINGKASAN
if halaman == "Ringkasan Eksekutif":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Pangsa QRIS (jumlah transaksi)", pct(df["is_qris"].mean()), f"{len(q):,} dari {len(df):,} transaksi", accent=True)
    with c2:
        kpi("Pangsa QRIS (nilai)", pct(q["nilai_transaksi_netto_idr"].sum() / df["nilai_transaksi_netto_idr"].sum()), "dari total nilai netto")
    with c3:
        kpi("Total nilai netto", rp(df["nilai_transaksi_netto_idr"].sum()), "seluruh metode pembayaran")
    with c4:
        kpi("Rata-rata per transaksi", rp(df["nilai_transaksi_netto_idr"].mean()), f"QRIS: {rp(q['nilai_transaksi_netto_idr'].mean())}")

    st.subheader("Bauran metode pembayaran")
    mix = df.groupby("metode_pembayaran").agg(
        transaksi=("transaksi_id", "count"),
        nilai=("nilai_transaksi_netto_idr", "sum"),
        rata_nilai=("nilai_transaksi_netto_idr", "mean"),
    ).reset_index()
    mix["pangsa"] = mix["transaksi"] / mix["transaksi"].sum()
    a, b = st.columns(2)
    a.plotly_chart(lg(px.pie(mix, names="metode_pembayaran", values="transaksi", hole=0.6, color="metode_pembayaran", color_discrete_map=PAY,
                          title="Pangsa jumlah transaksi")), width="stretch", theme=None)
    b.plotly_chart(nl(px.bar(mix.sort_values("nilai"), x="nilai", y="metode_pembayaran", orientation="h", color="metode_pembayaran", color_discrete_map=PAY,
                          title="Total nilai netto (IDR)")), width="stretch", theme=None)

    # Kelompok digital non-tunai vs tunai
    digital = df[df["metode_pembayaran"] != "COD (tunai)"]
    st.caption("QRIS = QRIS Bank / E-Wallet. Dompet Digital = ShopeePay, GoPay, OVO, DANA (dompet tertutup milik platform).")
    st.subheader("Intelijen otomatis")
    notes = []
    top = mix.sort_values("pangsa", ascending=False).iloc[0]
    notes.append(f"Metode dominan adalah **{top['metode_pembayaran']}** ({pct(top['pangsa'])}); QRIS berada di peringkat "
                 f"**{int(mix['pangsa'].rank(ascending=False)[mix['metode_pembayaran'] == QRIS].iloc[0])}** dengan pangsa {pct(df['is_qris'].mean())}.")
    notes.append(f"Pembayaran non-tunai (di luar COD) mencakup **{pct(len(digital) / len(df))}** transaksi, sedangkan COD masih {pct(1 - len(digital) / len(df))}.")
    aov = df.groupby("metode_pembayaran")["nilai_transaksi_netto_idr"].mean()
    notes.append(f"Rata-rata nilai transaksi QRIS {rp(aov[QRIS])} dibanding {rp(df['nilai_transaksi_netto_idr'].mean())} untuk seluruh metode.")
    H, p_h = kruskal(*[g["nilai_transaksi_netto_idr"].values for _, g in df.groupby("metode_pembayaran")])
    notes.append(f"Uji Kruskal-Wallis terhadap nilai transaksi antar metode pembayaran: {signif_text(p_h)}.")
    for n in notes:
        st.markdown(f"- {n}")
    st.info("Catatan: data berasal dari transaksi e-commerce UMKM (bukan data nasional BI), sehingga pangsa QRIS di sini "
            "menggambarkan perilaku pembeli UMKM online dalam sampel ini, bukan seluruh ekonomi digital Indonesia.")

# ------------------------------------------------------------------ 2. TREN
elif halaman == "Tren QRIS":
    gran = st.radio("Granularitas", ["Bulanan", "Kuartalan"], horizontal=True)
    key = "bulan" if gran == "Bulanan" else "kuartal"
    t = df.groupby(key).agg(transaksi=("transaksi_id", "count"), qris=("is_qris", "sum"),
                            nilai=("nilai_transaksi_netto_idr", "sum")).reset_index()
    t["pangsa_qris"] = t["qris"] / t["transaksi"]
    t["nilai_qris"] = df[df["is_qris"] == 1].groupby(key)["nilai_transaksi_netto_idr"].sum().reindex(t[key]).fillna(0).values
    t["pangsa_nilai_qris"] = t["nilai_qris"] / t["nilai"]

    st.caption("Periode paling akhir bisa belum lengkap (data terputus di tengah bulan/kuartal), tafsirkan dengan hati-hati.")
    a, b = st.columns(2)
    a.plotly_chart(px.line(t, x=key, y=["transaksi", "qris"], markers=True, color_discrete_map=SERIES,
                           title="Volume transaksi total vs QRIS"), width="stretch", theme=None)
    b.plotly_chart(px.line(t, x=key, y=["pangsa_qris", "pangsa_nilai_qris"], markers=True, color_discrete_map=SERIES,
                           title="Pangsa QRIS (jumlah & nilai)"), width="stretch", theme=None)

    mm = df.groupby([key, "metode_pembayaran"]).size().reset_index(name="n")
    mm["pangsa"] = mm["n"] / mm.groupby(key)["n"].transform("sum")
    st.plotly_chart(px.area(mm, x=key, y="pangsa", color="metode_pembayaran", color_discrete_map=PAY,
                            title="Bauran metode pembayaran dari waktu ke waktu"), width="stretch", theme=None)

    # Uji tren: regresi logistik is_qris ~ waktu
    waktu = (df["timestamp_transaksi"] - df["timestamp_transaksi"].min()).dt.days.values.reshape(-1, 1) / 365
    lr = LogisticRegression().fit(waktu, df["is_qris"])
    coef = lr.coef_[0][0]
    from scipy.stats import pointbiserialr
    r, p = pointbiserialr(df["is_qris"], waktu.ravel())
    arah = "naik" if coef > 0 else "turun"
    st.subheader("Uji tren")
    st.markdown(f"Koefisien waktu (regresi logistik) = **{coef:.3f}** per tahun, artinya kecenderungan memilih QRIS {arah}; "
                f"korelasi point-biserial r = {r:.3f}, p = {p:.3f} → tren {signif_text(p)}.")

    ty = df.groupby("tahun").agg(n=("transaksi_id", "count"), qris=("is_qris", "mean"),
                                 nilai=("nilai_transaksi_netto_idr", "sum")).reset_index()
    st.dataframe(ty.rename(columns={"n": "Transaksi", "qris": "Pangsa QRIS", "nilai": "Nilai netto (IDR)"})
                 .style.format({"Pangsa QRIS": "{:.1%}", "Nilai netto (IDR)": "{:,.0f}"}), hide_index=True)

# ------------------------------------------------------------------ 3. SEGMENTASI
elif halaman == "Segmentasi Pengguna":
    dim_map = {
        "Kelompok usia": "kelompok_usia", "Gender": "gender_pembeli", "Platform e-commerce": "platform_ecommerce",
        "Kategori produk": "kategori_produk", "Wilayah pengiriman": "wilayah_pengiriman",
        "Ekspedisi": "layanan_ekspedisi",
    }
    pilih = st.selectbox("Dimensi segmentasi", list(dim_map))
    col = dim_map[pilih]
    s = df.groupby(col).agg(transaksi=("is_qris", "size"), pangsa_qris=("is_qris", "mean"),
                            rata_nilai=("nilai_transaksi_netto_idr", "mean")).reset_index()
    base = df["is_qris"].mean()
    s["selisih_vs_rata2_pp"] = (s["pangsa_qris"] - base) * 100
    fig = px.bar(s.sort_values("pangsa_qris"), x="pangsa_qris", y=col, orientation="h",
                 title=f"Pangsa QRIS menurut {pilih.lower()}", text=s.sort_values("pangsa_qris")["pangsa_qris"].map(pct))
    fig.add_vline(x=base, line_dash="dash", annotation_text="rata-rata")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.dataframe(s.style.format({"pangsa_qris": "{:.1%}", "rata_nilai": "{:,.0f}", "selisih_vs_rata2_pp": "{:+.1f}"}), hide_index=True)

    p, v = chi_test(df, col)
    st.markdown(f"**Uji chi-square** (QRIS vs {pilih.lower()}): p = {p:.4f}, Cramér's V = {v:.3f} → perbedaan {signif_text(p)}.")
    if not np.isnan(p) and p >= 0.05:
        st.info("Perbedaan pangsa antar segmen kecil dan dapat terjadi secara kebetulan; hindari menyimpulkan bahwa satu segmen "
                "'lebih menyukai' QRIS tanpa bukti tambahan.")

    st.subheader("Ringkasan seluruh dimensi")
    rows = []
    for nm, c in dim_map.items():
        pp, vv = chi_test(df, c)
        rows.append({"Dimensi": nm, "p-value": pp, "Cramér's V": vv, "Kesimpulan": signif_text(pp)})
    st.dataframe(pd.DataFrame(rows).style.format({"p-value": "{:.4f}", "Cramér's V": "{:.3f}"}), hide_index=True)

# ------------------------------------------------------------------ 4. GEOGRAFI
elif halaman == "Geografi":
    sisi = st.radio("Sisi provinsi", ["Pembeli", "Penjual"], horizontal=True)
    col = "provinsi_pembeli" if sisi == "Pembeli" else "provinsi_penjual"
    g = df.groupby(col).agg(transaksi=("is_qris", "size"), qris=("is_qris", "sum"), pangsa_qris=("is_qris", "mean"),
                            nilai=("nilai_transaksi_netto_idr", "sum")).reset_index()
    min_n = st.slider("Minimum transaksi per provinsi (untuk membandingkan pangsa)", 10, 200, 50)
    gv = g[g["transaksi"] >= min_n]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g.sort_values("transaksi").tail(15), x="transaksi", y=col, orientation="h",
                          title="15 provinsi dengan transaksi terbanyak"), width="stretch", theme=None)
    b.plotly_chart(px.bar(gv.sort_values("pangsa_qris").tail(15), x="pangsa_qris", y=col, orientation="h",
                          title=f"15 provinsi dengan pangsa QRIS tertinggi (n ≥ {min_n})"), width="stretch", theme=None)
    p, v = chi_test(df, col)
    st.markdown(f"Uji chi-square QRIS vs {col.replace('_', ' ')}: p = {p:.4f}, V = {v:.3f} → {signif_text(p)}.")

    st.subheader("Arus perdagangan antar provinsi (penjual → pembeli)")
    flow = df.groupby(["provinsi_penjual", "provinsi_pembeli"]).size().reset_index(name="n")
    top_flow = flow.sort_values("n", ascending=False).head(15)
    top_flow["rute"] = top_flow["provinsi_penjual"] + " → " + top_flow["provinsi_pembeli"]
    st.plotly_chart(px.bar(top_flow.sort_values("n"), x="n", y="rute", orientation="h"), width="stretch", theme=None)
    t3 = df[df["wilayah_pengiriman"] == "Wilayah Tertinggal / 3T"]
    st.markdown(f"Wilayah 3T: {len(t3):,} transaksi ({pct(len(t3) / len(df))}), pangsa QRIS {pct(t3['is_qris'].mean())} "
                f"vs {pct(df[df['wilayah_pengiriman'] != 'Wilayah Tertinggal / 3T']['is_qris'].mean())} di wilayah lain.")

# ------------------------------------------------------------------ 5. PERILAKU
elif halaman == "Perilaku & Loyalitas":
    m = df.groupby("metode_pembayaran").agg(
        transaksi=("is_qris", "size"), repeat_order=("repeat", "mean"), rating=("rating_produk", "mean"),
        loyalitas=("skor_loyalitas_pelanggan", "mean"), terlambat=("terlambat", "mean"),
        sens_ongkir=("indeks_sensitivitas_ongkir", "mean"), efektivitas_diskon=("rasio_efektivitas_diskon", "mean"),
    ).reset_index()
    st.dataframe(m.style.format({"repeat_order": "{:.1%}", "rating": "{:.2f}", "loyalitas": "{:.3f}", "terlambat": "{:.1%}",
                                 "sens_ongkir": "{:.3f}", "efektivitas_diskon": "{:.3f}"}), hide_index=True)

    met = st.selectbox("Metrik", ["repeat_order", "rating", "loyalitas", "terlambat", "sens_ongkir", "efektivitas_diskon"])
    st.plotly_chart(nl(px.bar(m.sort_values(met), x=met, y="metode_pembayaran", orientation="h",
                              color="metode_pembayaran", color_discrete_map=PAY)), width="stretch", theme=None)

    churn = pd.crosstab(df["metode_pembayaran"], df["kategori_risiko_churn"], normalize="index")
    churn = churn[[c for c in ["Rendah", "Sedang", "Tinggi", "Kritis"] if c in churn.columns]]
    st.plotly_chart(px.bar(churn.reset_index().melt(id_vars="metode_pembayaran"), x="value", y="metode_pembayaran",
                           color="kategori_risiko_churn", color_discrete_map=CHURN, orientation="h", title="Komposisi risiko churn per metode pembayaran"),
                    width="stretch", theme=None)

    st.subheader("Uji beda QRIS vs non-QRIS")
    rows = []
    for nm, c in [("Rating produk", "rating_produk"), ("Skor loyalitas", "skor_loyalitas_pelanggan"),
                  ("Nilai netto", "nilai_transaksi_netto_idr"), ("Sensitivitas ongkir", "indeks_sensitivitas_ongkir"),
                  ("Efektivitas diskon", "rasio_efektivitas_diskon")]:
        from scipy.stats import mannwhitneyu
        a_, b_ = q[c], df[df["is_qris"] == 0][c]
        _, pv = mannwhitneyu(a_, b_)
        rows.append({"Variabel": nm, "Rata-rata QRIS": a_.mean(), "Rata-rata non-QRIS": b_.mean(), "p-value (Mann-Whitney)": pv,
                     "Kesimpulan": signif_text(pv)})
    st.dataframe(pd.DataFrame(rows).style.format({"Rata-rata QRIS": "{:,.3f}", "Rata-rata non-QRIS": "{:,.3f}",
                                                   "p-value (Mann-Whitney)": "{:.4f}"}), hide_index=True)
    for p_, lbl in [(chi_test(df.assign(r=df["repeat"]), "r")[0], "repeat order")]:
        st.markdown(f"Hubungan QRIS dengan {lbl}: {signif_text(p_)}.")

    st.subheader("Ulasan konsumen pengguna QRIS")
    n_show = st.slider("Jumlah contoh", 1, 10, 3)
    for _, r_ in q.sample(min(n_show, len(q)), random_state=1).iterrows():
        st.markdown(f"> {r_['teks_ulasan_konsumen']}  \n> ⭐ {r_['rating_produk']} · {r_['kategori_produk']} · {r_['platform_ecommerce']}")

# ------------------------------------------------------------------ 6. MODEL
elif halaman == "Model & Klaster":
    tab1, tab2 = st.tabs(["Prediksi adopsi QRIS", "Segmentasi K-Means"])

    with tab1:
        st.markdown("Regresi logistik memprediksi apakah transaksi dibayar dengan QRIS. AUC ≈ 0,5 berarti fitur yang tersedia "
                    "tidak membedakan pengguna QRIS.")
        num = ["usia_pembeli", "nilai_transaksi_netto_idr", "diskon_voucher_platform_idr", "ongkos_kirim_riil_idr",
               "durasi_pengiriman_hari", "rating_produk", "indeks_sensitivitas_ongkir", "skor_loyalitas_pelanggan"]
        cat = ["platform_ecommerce", "kategori_produk", "wilayah_pengiriman", "gender_pembeli"]
        X = pd.get_dummies(df[num + cat], columns=cat, drop_first=True).astype(float)
        y = df["is_qris"]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        auc = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
        kpi("AUC (data uji)", f"{auc:.3f}", "0,5 = setara tebakan acak")
        imp = pd.DataFrame({"fitur": X.columns, "koefisien": clf.coef_[0]})
        imp["abs"] = imp["koefisien"].abs()
        imp = imp.sort_values("abs").tail(12)
        st.plotly_chart(px.bar(imp, x="koefisien", y="fitur", orientation="h", title="Koefisien terstandar (12 teratas)"),
                        width="stretch", theme=None)
        if auc < 0.6:
            st.warning("Daya prediksi rendah: karakteristik pembeli/transaksi pada data ini hampir tidak menjelaskan pilihan QRIS. "
                       "Koefisien di atas jangan ditafsirkan sebagai faktor penentu.")

    with tab2:
        feats = ["usia_pembeli", "nilai_transaksi_netto_idr", "skor_loyalitas_pelanggan", "indeks_sensitivitas_ongkir",
                 "rasio_efektivitas_diskon", "rating_produk"]
        k = st.slider("Jumlah klaster (k)", 2, 8, 4)
        Z = StandardScaler().fit_transform(df[feats])
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        d2 = df.assign(klaster=(km.labels_ + 1).astype(str))
        prof = d2.groupby("klaster").agg(n=("is_qris", "size"), **{f: (f, "mean") for f in feats},
                                         pangsa_qris=("is_qris", "mean"), repeat=("repeat", "mean")).reset_index()
        st.dataframe(prof.style.format({f: "{:,.2f}" for f in feats} | {"pangsa_qris": "{:.1%}", "repeat": "{:.1%}"}), hide_index=True)
        from sklearn.decomposition import PCA
        pc = PCA(2, random_state=0).fit_transform(Z)
        samp = pd.DataFrame({"PC1": pc[:, 0], "PC2": pc[:, 1], "klaster": d2["klaster"]}).sample(min(3000, len(d2)), random_state=0)
        st.plotly_chart(px.scatter(samp, x="PC1", y="PC2", color="klaster", opacity=0.6, title="Proyeksi PCA klaster"),
                        width="stretch", theme=None)
        from sklearn.metrics import silhouette_score
        sil = silhouette_score(Z, km.labels_, sample_size=min(3000, len(Z)), random_state=0)
        st.caption(f"Silhouette score = {sil:.3f} (mendekati 0 berarti klaster saling tumpang tindih).")

# ------------------------------------------------------------------ INSIGHT & REKOMENDASI
elif halaman == "Insight & Rekomendasi":
    from scipy.stats import pointbiserialr, mannwhitneyu
    st.subheader("Insight utama")
    st.caption("Angka di bawah dihitung langsung dari data yang sedang dipilih di filter sidebar.")

    waktu = (df["timestamp_transaksi"] - df["timestamp_transaksi"].min()).dt.days
    r_t, p_t = pointbiserialr(df["is_qris"], waktu)
    dims = ["kelompok_usia", "gender_pembeli", "platform_ecommerce", "kategori_produk", "wilayah_pengiriman", "layanan_ekspedisi"]
    n_sig = sum(1 for c in dims if chi_test(df, c)[0] < 0.05)
    auc = auc_qris(df)
    st_ = df.groupby("status_keterlambatan_pengiriman").agg(rating=("rating_produk", "mean"), rep=("repeat", "mean"))
    tw, t1, t3 = "Tepat Waktu", "Terlambat 1-2 Hari", "Terlambat Kritis >3 Hari"
    ada_lambat = all(k in st_.index for k in (tw, t1, t3))
    _, p_rt = mannwhitneyu(q["rating_produk"], df[df["is_qris"] == 0]["rating_produk"])

    with st.expander("1. Pangsa QRIS di transaksi UMKM online stabil sepanjang periode pengamatan", expanded=True):
        st.markdown(f"**Evidence:** pangsa QRIS {pct(df['is_qris'].mean())} dari {len(df):,} transaksi; tren waktu {signif_text(p_t)} "
                    f"(r = {r_t:.3f}, p = {p_t:.2f}).\n\n"
                    "**Implikasi keputusan:** QRIS belum menunjukkan penguatan pangsa di checkout e-commerce UMKM, yang bersaing "
                    "dengan dompet digital milik platform.\n\n"
                    "**Keyakinan:** tinggi untuk sampel ini, rendah untuk generalisasi ke seluruh Indonesia karena hanya mencakup transaksi UMKM online.")
    with st.expander("2. Karakteristik pembeli dan transaksi hampir tidak menjelaskan pilihan QRIS"):
        st.markdown(f"**Evidence:** {n_sig} dari {len(dims)} dimensi segmentasi berbeda signifikan terhadap pilihan QRIS (chi-square, p < 0,05); "
                    f"model logistik hanya mencapai AUC {auc:.2f} (0,5 = tebakan acak).\n\n"
                    "**Implikasi keputusan:** promosi QRIS yang disasar menurut usia, gender, platform, atau kategori produk tidak punya "
                    "dasar kuat dari data ini. Dibutuhkan variabel lain seperti insentif, akses merchant, dan kebiasaan bayar.\n\n"
                    "**Keyakinan:** sedang. Uji dilakukan pada banyak dimensi sekaligus, jadi satu hasil signifikan bisa muncul karena kebetulan.")
    with st.expander("3. Ketepatan pengiriman, bukan metode pembayaran, yang membedakan kepuasan dan loyalitas"):
        if ada_lambat:
            ev = (f"rating rata-rata {st_.loc[tw, 'rating']:.2f} untuk pengiriman tepat waktu, {st_.loc[t1, 'rating']:.2f} untuk terlambat 1-2 hari, "
                  f"dan {st_.loc[t3, 'rating']:.2f} untuk terlambat kritis; repeat order {pct(st_.loc[tw, 'rep'])}, {pct(st_.loc[t1, 'rep'])}, "
                  f"dan {pct(st_.loc[t3, 'rep'])}. Sebaliknya, rating pengguna QRIS {q['rating_produk'].mean():.2f} vs "
                  f"{df[df['is_qris'] == 0]['rating_produk'].mean():.2f} non-QRIS ({signif_text(p_rt)}).")
        else:
            ev = "kategori keterlambatan tidak lengkap pada data terfilter; longgarkan filter."
        st.markdown(f"**Evidence:** {ev}\n\n"
                    "**Implikasi keputusan:** investasi pada keandalan logistik lebih berdampak pada retensi daripada pilihan metode bayar.\n\n"
                    "**Keyakinan:** tinggi untuk asosiasi; hubungan sebab-akibat belum terbukti karena rating dan loyalitas dapat saling memengaruhi.")

    st.subheader("Rekomendasi per pemangku kepentingan")
    rekom = pd.DataFrame([
        ["Bank Indonesia & PJP", "Ukur QRIS dengan pengguna aktif, merchant aktif, dan frekuensi, bukan hanya jumlah terdaftar", "Definisi 'aktif' perlu distandardisasi", "Tinggi, jangka pendek"],
        ["Bank Indonesia & PJP", "Susun data transaksi per kanal (e-commerce, merchant fisik) agar pangsa QRIS bisa dibandingkan", "Butuh kerja sama platform", "Tinggi, menengah"],
        ["Platform e-commerce", "Uji insentif QRIS secara eksperimen (A/B) sebelum menyasar segmen tertentu", "Promosi dapat menaikkan pemakaian sementara", "Menengah, menengah"],
        ["Penyedia logistik & UMKM", "Prioritaskan ketepatan pengiriman, terutama ke wilayah 3T yang durasinya paling panjang", "Biaya logistik 3T lebih tinggi", "Tinggi, berkelanjutan"],
        ["UMKM penjual", "Tawarkan beberapa metode bayar, dan pantau retensi menurut status pengiriman", "Manfaat berbeda menurut jenis usaha", "Menengah, berkelanjutan"],
    ], columns=["Pemangku kepentingan", "Rekomendasi", "Risiko / trade-off", "Prioritas"])
    pilih = st.multiselect("Filter pemangku kepentingan", rekom["Pemangku kepentingan"].unique(), default=list(rekom["Pemangku kepentingan"].unique()))
    st.dataframe(rekom[rekom["Pemangku kepentingan"].isin(pilih)], width="stretch", hide_index=True)

# ------------------------------------------------------------------ DECISION SUPPORT (WSM)
elif halaman == "Decision Support (WSM)":
    st.subheader("Decision Support: Prioritas Pengembangan QRIS")
    st.markdown(
        "Modul ini membandingkan alternatif wilayah menggunakan **Weighted Sum Model (WSM)**. "
        "Nilai kesiapan program dan potensi dampak ekonomi merupakan **asumsi ilustratif** "
        "untuk simulasi laporan Minggu 12, bukan statistik resmi."
    )
    st.warning(
        "Interpretasi: hasil ini adalah simulasi prioritas berdasarkan data dan bobot yang dimasukkan. "
        "Pertumbuhan transaksi regional yang digunakan harus diverifikasi terhadap sumber dan periode datanya "
        "sebelum dipakai untuk keputusan nyata."
    )

    # Matriks keputusan sesuai simulasi laporan Minggu 12
    wsm_data = pd.DataFrame({
        "Alternatif": ["Balinusra", "Sulampua", "Kalimantan"],
        "Pertumbuhan QRIS (%)": [120.5, 93.5, 39.6],
        "Kesiapan Program (1-5)": [3, 3, 4],
        "Potensi Dampak Ekonomi (1-5)": [5, 4, 3],
    })

    st.markdown("#### 1. Matriks keputusan")
    st.dataframe(wsm_data, hide_index=True, use_container_width=True)
    st.caption(
        "C1: pertumbuhan QRIS (benefit); C2: kesiapan program (benefit); "
        "C3: potensi dampak ekonomi (benefit)."
    )

    st.markdown("#### 2. Bobot kriteria")
    c1, c2, c3 = st.columns(3)
    c1.metric("C1 · Pertumbuhan QRIS", "0,50 (50%)")
    c2.metric("C2 · Kesiapan program", "0,25 (25%)")
    c3.metric("C3 · Potensi dampak", "0,25 (25%)")
    st.caption("Bobot awal ditetapkan sebagai asumsi tim project untuk simulasi; bukan bobot resmi Bank Indonesia.")

    def hitung_wsm(data, weights):
        cols = ["Pertumbuhan QRIS (%)", "Kesiapan Program (1-5)", "Potensi Dampak Ekonomi (1-5)"]
        norm = data[cols].astype(float).copy()
        for col in cols:
            maximum = norm[col].max()
            norm[col] = norm[col] / maximum if maximum else 0.0
        hasil = pd.DataFrame({"Alternatif": data["Alternatif"]})
        for i, col in enumerate(cols):
            hasil[f"C{i+1} Normalisasi"] = norm[col]
        hasil["Skor WSM"] = (
            hasil["C1 Normalisasi"] * weights[0]
            + hasil["C2 Normalisasi"] * weights[1]
            + hasil["C3 Normalisasi"] * weights[2]
        )
        hasil["Peringkat"] = hasil["Skor WSM"].rank(method="min", ascending=False).astype(int)
        return hasil.sort_values(["Peringkat", "Alternatif"]), norm

    bobot_awal = [0.50, 0.25, 0.25]
    hasil_awal, norm_awal = hitung_wsm(wsm_data, bobot_awal)

    st.markdown("#### 3. Normalisasi dan perhitungan WSM")
    st.latex(r"R_{ij}=\frac{X_{ij}}{X_{j,\max}},\qquad V_i=\sum_{j=1}^{n}W_jR_{ij}")
    st.dataframe(
        hasil_awal.style.format({
            "C1 Normalisasi": "{:.4f}", "C2 Normalisasi": "{:.4f}",
            "C3 Normalisasi": "{:.4f}", "Skor WSM": "{:.4f}"
        }),
        hide_index=True, use_container_width=True
    )

    with st.expander("Lihat perhitungan manual", expanded=False):
        for _, row in hasil_awal.iterrows():
            st.markdown(
                f"**{row['Alternatif']}** = "
                f"(0,50 × {row['C1 Normalisasi']:.4f}) + "
                f"(0,25 × {row['C2 Normalisasi']:.4f}) + "
                f"(0,25 × {row['C3 Normalisasi']:.4f}) "
                f"= **{row['Skor WSM']:.4f}**"
            )

    st.markdown("#### 4. Hasil perangkingan")
    st.dataframe(
        hasil_awal[["Peringkat", "Alternatif", "Skor WSM"]].style.format({"Skor WSM": "{:.4f}"}),
        hide_index=True, use_container_width=True
    )
    pemenang = hasil_awal.iloc[0]
    st.success(
        f"Prioritas tertinggi pada simulasi ini: **{pemenang['Alternatif']}** "
        f"(skor WSM {pemenang['Skor WSM']:.4f})."
    )

    st.markdown("#### 5. Analisis sensitivitas sederhana")
    st.write(
        "Bobot pertumbuhan QRIS diturunkan dari 0,50 menjadi 0,40. "
        "Bobot kesiapan program dan potensi dampak ekonomi masing-masing dinaikkan menjadi 0,30."
    )
    bobot_sens = [0.40, 0.30, 0.30]
    hasil_sens, _ = hitung_wsm(wsm_data, bobot_sens)
    banding = hasil_awal[["Alternatif", "Skor WSM", "Peringkat"]].merge(
        hasil_sens[["Alternatif", "Skor WSM", "Peringkat"]],
        on="Alternatif", suffixes=(" Awal", " Sensitivitas")
    )
    banding["Perubahan Skor"] = banding["Skor WSM Sensitivitas"] - banding["Skor WSM Awal"]
    st.dataframe(
        banding.style.format({
            "Skor WSM Awal": "{:.4f}", "Skor WSM Sensitivitas": "{:.4f}",
            "Perubahan Skor": "{:+.4f}"
        }),
        hide_index=True, use_container_width=True
    )
    tetap = (banding["Peringkat Awal"] == banding["Peringkat Sensitivitas"]).all()
    if tetap:
        st.info("Urutan peringkat tidak berubah pada skenario sensitivitas ini.")
    else:
        st.warning("Urutan peringkat berubah pada skenario sensitivitas ini.")

    st.markdown("#### 6. Rekomendasi dan batasan")
    st.markdown(
        f"Pada bobot awal, **{pemenang['Alternatif']}** memperoleh skor tertinggi. "
        "Hasil ini dapat menjadi bahan pertimbangan untuk memprioritaskan program pengembangan QRIS, "
        "tetapi bukan keputusan final. Validasi data regional, kesiapan pelaksanaan, dan masukan stakeholder "
        "tetap diperlukan."
    )
    st.download_button(
        "Unduh hasil perhitungan WSM (CSV)",
        hasil_awal.to_csv(index=False).encode("utf-8"),
        "qriscope_hasil_wsm.csv",
        "text/csv"
    )

# ------------------------------------------------------------------ KUALITAS DATA
elif halaman == "Kualitas Data":
    st.subheader("Kualitas data")
    kual = pd.DataFrame([
        ["Relevansi", "Sedang", "Memuat metode pembayaran QRIS, tetapi hanya transaksi e-commerce UMKM, bukan seluruh pembayaran digital"],
        ["Kredibilitas sumber", "Perlu dikonfirmasi", "Dataset berlabel 'enriched' dengan kolom turunan (skor loyalitas, penalaran CoT, posterior confidence); asal-usul dan metode pembentukannya perlu dipastikan"],
        ["Kelengkapan", "Baik", "Tidak ada nilai kosong; namun tidak ada data pengguna aktif atau merchant"],
        ["Keterbandingan", "Terbatas", "Hanya satu sumber data transaksi UMKM; belum ada data pembanding tingkat nasional"],
        ["Kemutakhiran", "Memadai", f"Data sampai {df_all['timestamp_transaksi'].max():%d %B %Y}; bulan terakhir belum lengkap"],
    ], columns=["Dimensi", "Penilaian", "Alasan"])
    st.dataframe(kual, width="stretch", hide_index=True)

    sel = (df_all["nilai_transaksi_bruto_idr"] - df_all["diskon_voucher_platform_idr"] + df_all["ongkos_kirim_riil_idr"]
           - df_all["subsidi_gratis_ongkir_idr"] - df_all["nilai_transaksi_netto_idr"])
    cek = pd.DataFrame([
        ["Jumlah baris", f"{len(df_all):,}"],
        ["Jumlah kolom", f"{df_all.shape[1]}"],
        ["Total nilai kosong", f"{int(df_all.isna().sum().sum())}"],
        ["ID transaksi duplikat", f"{int(df_all['transaksi_id'].duplicated().sum())}"],
        ["Baris duplikat penuh", f"{int(df_all.drop(columns=['bulan', 'kuartal', 'tahun', 'is_qris', 'repeat', 'terlambat', 'kelompok_usia']).duplicated().sum())}"],
        ["Selisih hitung netto (bruto - diskon + ongkir - subsidi) tidak nol", f"{int((sel != 0).sum())} baris"],
        ["Rating di luar 1-5", f"{int((~df_all['rating_produk'].between(1, 5)).sum())}"],
        ["Durasi pengiriman negatif", f"{int((df_all['durasi_pengiriman_hari'] < 0).sum())}"],
        ["Bulan terakhir (data parsial)", f"{df_all['timestamp_transaksi'].max():%b %Y}"],
    ], columns=["Pemeriksaan otomatis", "Hasil"])
    st.dataframe(cek, width="stretch", hide_index=True)
    st.subheader("Data yang masih dibutuhkan")
    st.markdown("Seri waktu nasional dengan definisi seragam per kanal pembayaran. Pengguna aktif, frekuensi transaksi, dan merchant aktif. "
                "Populasi, jumlah UMKM, akses internet, dan literasi digital per wilayah. Data biaya merchant (MDR) dan insentif yang diterima pembeli. "
                "Keterangan asal-usul dan metode pengayaan dataset.")

# ------------------------------------------------------------------ 7. EXPLORER
else:
    cols = st.multiselect("Kolom", list(df.columns), default=[
        "transaksi_id", "timestamp_transaksi", "kategori_produk", "platform_ecommerce", "metode_pembayaran",
        "nilai_transaksi_netto_idr", "provinsi_pembeli", "rating_produk"])
    st.dataframe(df[cols].head(1000), width="stretch")
    st.download_button("Unduh data terfilter (CSV)", df[cols].to_csv(index=False).encode("utf-8"),
                       "qriscope_filtered.csv", "text/csv")
    st.download_button("Unduh ringkasan tren bulanan (CSV)",
                       df.groupby("bulan").agg(transaksi=("is_qris", "size"), pangsa_qris=("is_qris", "mean"),
                                               nilai=("nilai_transaksi_netto_idr", "sum")).reset_index()
                       .to_csv(index=False).encode("utf-8"), "tren_bulanan.csv", "text/csv")