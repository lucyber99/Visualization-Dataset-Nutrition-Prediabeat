import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Prediabeat · EDA Nutrisi",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  CUSTOM CSS  — clinical-green dark theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── background ── */
[data-testid="stAppViewContainer"] { background: #070d1a; }
[data-testid="stSidebar"]          { background: #0b1320; border-right: 1px solid #14263d; }
[data-testid="stSidebar"] *        { color: #c9d8e8 !important; }

/* ── KPI card ── */
.kpi {
    background: linear-gradient(145deg,#0e1f35,#0a1628);
    border: 1px solid #1b3050;
    border-top: 3px solid var(--accent);
    border-radius: 14px;
    padding: 22px 18px;
    text-align: center;
}
.kpi .val  { font-size:2rem; font-weight:700; color:#e8f5f0;
             font-family:'JetBrains Mono',monospace; line-height:1.1; }
.kpi .lbl  { font-size:.72rem; color:#5f8aaa; text-transform:uppercase;
             letter-spacing:.09em; margin-top:5px; }
.kpi .sub  { font-size:.8rem; color:#34d399; margin-top:7px; font-weight:500; }

/* ── section header ── */
.sec-hd {
    display:flex; align-items:center; gap:12px;
    padding: 10px 0 12px;
    border-bottom: 1px solid #0f2035;
    margin-bottom: 16px;
}
.sec-dot {
    width:34px; height:34px; border-radius:9px; flex-shrink:0;
    display:flex; align-items:center; justify-content:center;
    font-size:.9rem; font-weight:700; color:#fff;
}
.sec-title { font-size:1.1rem; font-weight:600; color:#d4eaf8; }
.sec-sub   { font-size:.78rem; color:#3d6480; margin-top:2px; }

/* ── insight box ── */
.insight {
    background: rgba(16,185,129,.07);
    border: 1px solid rgba(16,185,129,.22);
    border-left: 3px solid #10b981;
    border-radius: 10px;
    padding: 14px 18px;
    font-size:.86rem; color:#b0cfc0; line-height:1.7;
    margin: 10px 0;
}
.insight strong { color:#34d399; }

/* ── missing badge ── */
.miss-high { color:#f87171; font-weight:600; }
.miss-med  { color:#fbbf24; font-weight:600; }
.miss-low  { color:#34d399; font-weight:600; }

/* ── tag pill ── */
.pill {
    display:inline-block; background:rgba(16,185,129,.15);
    border:1px solid rgba(16,185,129,.3); border-radius:20px;
    padding:3px 10px; font-size:.72rem; color:#34d399;
    margin:2px;
}

hr { border-color:#0f2035; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  LOAD DATASET ASLI (dataset_prediabeat_final.csv)
# ══════════════════════════════════════════════════════════════
DATA_PATH = "dataset_prediabeat_final.csv"

@st.cache_data
def build_dataset():
    df_raw = pd.read_csv(DATA_PATH)

    # ── Rename kolom agar konsisten (hilangkan tanda kurung & dash) ──
    rename_map = {
        'lemak_tak_jenuh_tunggal_g(MUFA)': 'lemak_tak_jenuh_tunggal_g',
        'lemak_tak_jenuh_ganda_g(PUFA)':   'lemak_tak_jenuh_ganda_g',
        'bahan-mentah':                    'bahan_mentah',
    }
    df_raw = df_raw.rename(columns=rename_map)

    cat_cols_17 = [
        'makanan_pokok','lemak_minyak','olahan','lauk_nabati','lauk_hewani',
        'seafood','bumbu','snack','dessert','dairy','bahan_mentah',
        'minuman','buah','ultraproses_kemasan','suplemen_nutrisi',
        'bahan_olesan_tabur','fast_food',
    ]

    # ── Bersihkan kategori_spesifik: gabungkan label kotor/ambigu ke 'Others' ──
    valid_kat = ['Nasi', 'Masakan', 'Lauk', 'Sayur', 'Buah', 'Snack', 'Minuman']
    df_raw['kategori_spesifik'] = df_raw['kategori_spesifik'].astype(str).str.strip()
    df_raw['kategori_spesifik'] = df_raw['kategori_spesifik'].apply(
        lambda x: x if x in valid_kat else 'Others'
    )

    return df_raw, cat_cols_17

df, CAT_COLS = build_dataset()

NUTRISI_COLS = [
    'kalori_kal','karbohidrat_g','starch_g','serat_g','gula_g',
    'protein_g','lemak_g','lemak_jenuh_g','lemak_trans_g',
    'lemak_tak_jenuh_tunggal_g','lemak_tak_jenuh_ganda_g',
    'sodium_mg','glikemik_indeks','zinc_mg','net_carbo_g',
]
LABEL = {
    'kalori_kal':'Kalori (kal)',        'karbohidrat_g':'Karbohidrat (g)',
    'starch_g':'Starch (g)',            'serat_g':'Serat (g)',
    'gula_g':'Gula (g)',                'protein_g':'Protein (g)',
    'lemak_g':'Lemak Total (g)',        'lemak_jenuh_g':'Lemak Jenuh (g)',
    'lemak_trans_g':'Lemak Trans (g)',  'lemak_tak_jenuh_tunggal_g':'MUFA (g)',
    'lemak_tak_jenuh_ganda_g':'PUFA (g)','sodium_mg':'Sodium (mg)',
    'glikemik_indeks':'Glikemik Indeks','zinc_mg':'Zinc (mg)',
    'net_carbo_g':'Net Carbo (g)',
}

PALETTE = [
    '#10b981','#34d399','#6ee7b7','#f59e0b','#fb923c',
    '#60a5fa','#a78bfa','#f472b6','#4ade80','#38bdf8',
    '#e879f9','#facc15','#2dd4bf','#f87171','#c084fc','#fb7185','#a3e635',
]

def pl(**kw):
    base = dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(7,13,26,0.7)',
        font=dict(family='Inter', color='#7a9ab8', size=11),
        margin=dict(t=52, b=36, l=10, r=10),
        xaxis=dict(gridcolor='#0f2035', linecolor='#1b3050', zerolinecolor='#0f2035'),
        yaxis=dict(gridcolor='#0f2035', linecolor='#1b3050', zerolinecolor='#0f2035'),
        legend=dict(bgcolor='rgba(7,13,26,.85)', bordercolor='#1b3050', borderwidth=1),
    )
    return {**base, **kw}


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:6px 0 22px'>
        <div style='font-size:1.35rem;font-weight:700;color:#10b981;letter-spacing:-.02em'>🥗 Prediabeat</div>
        <div style='font-size:.72rem;color:#2d5065;margin-top:2px'>EDA Nutrisi Dashboard</div>
    </div>""", unsafe_allow_html=True)

    page = st.radio("", [
        "🏠  Overview",
        "📊  Distribusi Nutrisi",
        "🔗  Korelasi & Outlier",
        "🔖  17 Kategori Multihot",
        "⚙️  Feature Engineering",
    ], label_visibility="collapsed")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:.72rem;color:#2d5065;line-height:1.8'>
        <b style='color:#4a7a96'>Dataset</b><br>
        Prediabeat · Nutrisi Pangan<br><br>
        <b style='color:#4a7a96'>Sumber</b><br>
        bahan_mentah_dan_olahan<br>
        makanan_kemasan_dan_cepat_saji<br>
        kategori_jenis_makanan<br><br>
        <b style='color:#4a7a96'>Kategori</b><br>
        8 kategori spesifik<br>
        17 kategori multihot
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style='padding:4px 0 2px'>
    <div style='font-size:2rem;font-weight:700;
        background:linear-gradient(135deg,#10b981,#34d399,#60a5fa);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        background-clip:text;line-height:1.15'>
        EDA Nutrisi · Prediabeat
    </div>
    <div style='font-size:.88rem;color:#2d5065;margin-top:5px'>
        Exploratory Data Analysis — Dataset Bahan Pangan Indonesia
    </div>
</div>
<hr style='border-color:#0f2035;margin:14px 0 22px'>
""", unsafe_allow_html=True)

# ── global KPI ──
n_total = len(df)
n_kat   = df['kategori_spesifik'].nunique()
miss_gi = df['glikemik_indeks'].isna().mean() * 100
avg_kal = df['kalori_kal'].mean()

c1,c2,c3,c4 = st.columns(4)
for col, val, lbl, sub, acc in [
    (c1, f"{n_total:,}",       "Total Data",                "2 sumber digabung",       "#10b981"),
    (c2, f"{len(NUTRISI_COLS)}","Fitur Nutrisi",            "incl. net carbo",          "#60a5fa"),
    (c3, f"{miss_gi:.0f}%",    "Missing · Glikemik Indeks","kolom paling banyak NaN",  "#f59e0b"),
    (c4, f"{avg_kal:.0f} kal", "Rata-rata Kalori",         "per 100 g bahan",          "#a78bfa"),
]:
    col.markdown(f"""
    <div class='kpi' style='--accent:{acc}'>
        <div class='val'>{val}</div>
        <div class='lbl'>{lbl}</div>
        <div class='sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='margin-top:26px'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#10b981,#059669)'>📋</div>
        <div><div class='sec-title'>Gambaran Dataset</div>
        <div class='sec-sub'>Komposisi & missing value setiap kolom nutrisi</div></div>
    </div>""", unsafe_allow_html=True)

    # ── missing value bar chart ──
    miss = pd.DataFrame({
        'kolom': NUTRISI_COLS,
        'label': [LABEL[c] for c in NUTRISI_COLS],
        'missing_pct': [df[c].isna().mean()*100 for c in NUTRISI_COLS],
        'non_zero_pct': [(df[c].dropna() == 0).mean()*100 for c in NUTRISI_COLS],
    }).sort_values('missing_pct', ascending=True)

    fig_miss = go.Figure()
    fig_miss.add_trace(go.Bar(
        y=miss['label'], x=miss['missing_pct'], orientation='h',
        marker=dict(color=miss['missing_pct'],
                    colorscale=[[0,'#10b981'],[0.4,'#f59e0b'],[1,'#f87171']],
                    cmin=0, cmax=70),
        text=[f"{v:.1f}%" for v in miss['missing_pct']],
        textposition='outside', textfont=dict(color='#7a9ab8', size=10),
        name='% Missing',
    ))
    fig_miss.update_layout(**pl(
        title=dict(text='Persentase Missing Value per Kolom Nutrisi',
                   font=dict(color='#d4eaf8', size=14)),
        xaxis_title='% Missing', yaxis_title='', height=430,
        xaxis=dict(range=[0, 85], gridcolor='#0f2035'),
    ))
    st.plotly_chart(fig_miss, use_container_width=True, config={'displayModeBar': False})

    st.markdown("""<div class='insight'>
        📌 <strong>Glikemik Indeks</strong> memiliki missing value tertinggi (~65%) karena data GI
        belum sepenuhnya tersedia untuk semua bahan pangan. Kolom <strong>Starch, MUFA, PUFA</strong>
        missing karena hanya tersedia di sumber TKPI & Nutricheck, tidak ada di Nutrinusa.
        3 makronutrien utama (<em>kalori, protein, karbohidrat</em>) memiliki missing value paling sedikit.
    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    ca, cb = st.columns(2)

    with ca:
        # Distribusi kategori spesifik
        kat_count = df['kategori_spesifik'].value_counts().reset_index()
        kat_count.columns = ['kategori', 'jumlah']
        fig_pie = go.Figure(go.Pie(
            labels=kat_count['kategori'], values=kat_count['jumlah'],
            marker=dict(colors=PALETTE[:len(kat_count)]),
            hole=0.45, textfont=dict(size=11),
        ))
        fig_pie.update_layout(**pl(
            title=dict(text='Distribusi Kategori Spesifik', font=dict(color='#d4eaf8', size=14)),
            height=360, showlegend=True,
            legend=dict(orientation='v', font=dict(size=10)),
        ))
        st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})

    with cb:
        # Distribusi 17 multihot (total per kategori)
        cat_totals = df[CAT_COLS].sum().sort_values(ascending=True).reset_index()
        cat_totals.columns = ['kategori', 'jumlah']
        cat_totals['kategori'] = cat_totals['kategori'].str.replace('_', ' ').str.title()
        fig_cat = go.Figure(go.Bar(
            x=cat_totals['jumlah'], y=cat_totals['kategori'], orientation='h',
            marker=dict(color=cat_totals['jumlah'], colorscale='Teal'),
            text=cat_totals['jumlah'], textposition='outside',
            textfont=dict(color='#7a9ab8', size=9),
        ))
        fig_cat.update_layout(**pl(
            title=dict(text='Jumlah Makanan per Kategori Multihot (17)', font=dict(color='#d4eaf8', size=14)),
            height=360, xaxis_title='Jumlah', yaxis_title='',
            margin=dict(t=50, b=30, l=10, r=40),
        ))
        st.plotly_chart(fig_cat, use_container_width=True, config={'displayModeBar': False})

    # Tabel ringkasan
    st.markdown("""<div class='sec-hd' style='margin-top:24px'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#60a5fa,#3b82f6)'>📋</div>
        <div><div class='sec-title'>Statistik Deskriptif</div></div>
    </div>""", unsafe_allow_html=True)
    desc = df[NUTRISI_COLS].describe().T.round(2)
    desc.index = [LABEL.get(i, i) for i in desc.index]
    st.dataframe(desc, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: DISTRIBUSI NUTRISI
# ══════════════════════════════════════════════════════════════
elif "Distribusi" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#34d399,#10b981)'>📊</div>
        <div><div class='sec-title'>Distribusi Setiap Nutrisi</div>
        <div class='sec-sub'>Histogram, KDE, dan persentase nilai nol</div></div>
    </div>""", unsafe_allow_html=True)

    selected = st.selectbox(
        "Pilih nutrisi:",
        NUTRISI_COLS,
        format_func=lambda x: LABEL.get(x, x),
    )

    col_data = df[selected].dropna()
    pct_zero = (col_data == 0).mean() * 100
    pct_miss  = df[selected].isna().mean() * 100
    q1, q3    = col_data.quantile([0.25, 0.75])
    iqr       = q3 - q1
    n_outlier = ((col_data < q1-1.5*iqr) | (col_data > q3+1.5*iqr)).sum()

    # metric strip
    m1,m2,m3,m4,m5 = st.columns(5)
    for mc, v, l in [
        (m1, f"{col_data.mean():.2f}",  "Mean"),
        (m2, f"{col_data.median():.2f}","Median"),
        (m3, f"{col_data.std():.2f}",   "Std Dev"),
        (m4, f"{pct_miss:.1f}%",        "Missing"),
        (m5, f"{n_outlier}",            "Outlier (IQR)"),
    ]:
        mc.markdown(f"""<div class='kpi' style='--accent:#10b981;padding:14px 10px'>
            <div class='val' style='font-size:1.4rem'>{v}</div>
            <div class='lbl'>{l}</div></div>""", unsafe_allow_html=True)
    st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)

    # Histogram
    fig_hist = go.Figure()
    counts, edges = np.histogram(col_data.clip(upper=col_data.quantile(0.99)), bins=50)
    fig_hist.add_trace(go.Bar(
        x=edges[:-1], y=counts, width=np.diff(edges),
        marker=dict(color='#10b981', opacity=0.75, line=dict(width=0)),
        name='Frekuensi',
    ))
    from scipy.stats import gaussian_kde
    kde_x = np.linspace(col_data.min(), col_data.quantile(0.99), 300)
    kde_y = gaussian_kde(col_data.dropna())(kde_x)
    kde_scale = counts.max() / kde_y.max()
    fig_hist.add_trace(go.Scatter(
        x=kde_x, y=kde_y * kde_scale, mode='lines',
        line=dict(color='#34d399', width=2.5), name='KDE',
    ))
    fig_hist.add_vline(x=col_data.mean(),   line_dash='dash', line_color='#f59e0b',
                       annotation_text='Mean', annotation_font_color='#f59e0b')
    fig_hist.add_vline(x=col_data.median(), line_dash='dot',  line_color='#60a5fa',
                       annotation_text='Median', annotation_font_color='#60a5fa')
    fig_hist.update_layout(**pl(
        title=dict(text=f'Distribusi {LABEL.get(selected,selected)}',
                   font=dict(color='#d4eaf8', size=14)),
        height=380, xaxis_title=LABEL.get(selected,selected), yaxis_title='Frekuensi',
    ))
    st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})

    # Distribusi per kategori spesifik (violin)
    df_clean = df[['kategori_spesifik', selected]].dropna()
    fig_vio = go.Figure()
    for i, kat in enumerate(df['kategori_spesifik'].unique()):
        vals = df_clean[df_clean['kategori_spesifik']==kat][selected]
        fig_vio.add_trace(go.Violin(
            y=vals, name=kat, box_visible=True, meanline_visible=True,
            fillcolor=PALETTE[i % len(PALETTE)], opacity=0.7,
            line_color=PALETTE[i % len(PALETTE)],
        ))
    fig_vio.update_layout(**pl(
        title=dict(text=f'{LABEL.get(selected,selected)} per Kategori Spesifik',
                   font=dict(color='#d4eaf8', size=14)),
        height=400, yaxis_title=LABEL.get(selected,selected),
        violinmode='group',
    ))
    st.plotly_chart(fig_vio, use_container_width=True, config={'displayModeBar': False})

    st.markdown(f"""<div class='insight'>
        📌 <strong>{LABEL.get(selected,selected)}</strong> —
        nilai rata-rata <strong>{col_data.mean():.2f}</strong>,
        median <strong>{col_data.median():.2f}</strong> (
        {'<span class="miss-high">' if pct_miss>30 else '<span class="miss-med">' if pct_miss>10 else '<span class="miss-low">'}
        {pct_miss:.1f}% missing</span>).
        Terdapat <strong>{n_outlier} outlier</strong> berdasarkan metode IQR.
        Nilai nol sebesar <strong>{pct_zero:.1f}%</strong> — perlu diverifikasi apakah benar nol atau data hilang.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: KORELASI & OUTLIER
# ══════════════════════════════════════════════════════════════
elif "Korelasi" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#60a5fa,#3b82f6)'>🔗</div>
        <div><div class='sec-title'>Korelasi Antar Nutrisi & Analisis Outlier</div>
        <div class='sec-sub'>Pearson correlation heatmap + boxplot IQR</div></div>
    </div>""", unsafe_allow_html=True)

    num_cols = [c for c in NUTRISI_COLS if c != 'kategori_spesifik']
    corr = df[num_cols].corr().round(2)
    labels_corr = [LABEL.get(c, c) for c in num_cols]

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=labels_corr, y=labels_corr,
        colorscale=[
            [0,'#1e3a5f'],[0.25,'#1d4ed8'],[0.5,'#334155'],
            [0.75,'#059669'],[1,'#10b981']
        ],
        zmin=-1, zmax=1,
        text=corr.values, texttemplate='%{text:.2f}',
        textfont=dict(size=9, color='white'),
        showscale=True,
        colorbar=dict(tickfont=dict(color='#7a9ab8'), outlinecolor='#1b3050', thickness=12),
    ))
    fig_corr.update_layout(**pl(
        title=dict(text='Heatmap Korelasi Antar Kolom Nutrisi',
                   font=dict(color='#d4eaf8', size=14)),
        height=560,
        xaxis=dict(tickfont=dict(size=9), tickangle=-40, gridcolor='rgba(0,0,0,0)'),
        yaxis=dict(tickfont=dict(size=9), gridcolor='rgba(0,0,0,0)'),
        margin=dict(t=50, b=80, l=10, r=10),
    ))
    st.plotly_chart(fig_corr, use_container_width=True, config={'displayModeBar': False})

    st.markdown("""<div class='insight'>
        🔍 <strong>Korelasi positif kuat</strong>: kalori–lemak (~0.7), karbohidrat–gula (~0.65),
        MUFA–PUFA (~0.6). <strong>Korelasi rendah</strong>: glikemik indeks dengan hampir semua nutrisi
        (akibat banyaknya data missing). Net carbo berkorelasi kuat dengan karbohidrat karena turunan langsungnya.
    </div>""", unsafe_allow_html=True)

    # Top correlated pairs
    st.markdown("<div style='margin-top:20px;font-size:.82rem;color:#4a7a96;font-weight:600;text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px'>Pasangan Nutrisi Berkorelasi Tinggi (|r| > 0.5)</div>", unsafe_allow_html=True)
    pairs = []
    for i in range(len(num_cols)):
        for j in range(i+1, len(num_cols)):
            r = corr.iloc[i,j]
            if abs(r) > 0.5:
                pairs.append({'Nutrisi A': LABEL.get(num_cols[i], num_cols[i]),
                               'Nutrisi B': LABEL.get(num_cols[j], num_cols[j]),
                               'Korelasi': round(r, 3)})
    if pairs:
        st.dataframe(pd.DataFrame(pairs).sort_values('Korelasi', key=abs, ascending=False),
                     use_container_width=True, hide_index=True)

    # Outlier boxplot
    st.markdown("""<div class='sec-hd' style='margin-top:28px'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#f59e0b,#d97706)'>📦</div>
        <div><div class='sec-title'>Boxplot & Outlier per Nutrisi</div></div>
    </div>""", unsafe_allow_html=True)

    sel_box = st.multiselect("Pilih nutrisi untuk boxplot:",
        num_cols, default=['kalori_kal','protein_g','lemak_g','karbohidrat_g'],
        format_func=lambda x: LABEL.get(x,x))

    if sel_box:
        fig_box = go.Figure()
        for i, col in enumerate(sel_box):
            fig_box.add_trace(go.Box(
                y=df[col].dropna(), name=LABEL.get(col,col),
                marker=dict(color=PALETTE[i % len(PALETTE)], outliercolor='#f87171',
                            size=3, symbol='circle-open'),
                line=dict(color=PALETTE[i % len(PALETTE)]),
                boxmean=True,
            ))
        fig_box.update_layout(**pl(
            title=dict(text='Boxplot Nutrisi — Deteksi Outlier (IQR)',
                       font=dict(color='#d4eaf8', size=14)),
            height=420, yaxis_title='Nilai',
        ))
        st.plotly_chart(fig_box, use_container_width=True, config={'displayModeBar': False})

        # Outlier count table
        iqr_tbl = []
        for col in sel_box:
            s = df[col].dropna()
            q1, q3 = s.quantile([.25, .75])
            iqr_ = q3 - q1
            n_out = ((s < q1-1.5*iqr_) | (s > q3+1.5*iqr_)).sum()
            iqr_tbl.append({'Nutrisi': LABEL.get(col,col),
                             'Q1': round(q1,2), 'Q3': round(q3,2),
                             'IQR': round(iqr_,2), 'Outlier (n)': n_out,
                             'Outlier (%)': f"{n_out/len(s)*100:.1f}%"})
        st.dataframe(pd.DataFrame(iqr_tbl), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: KATEGORI SPESIFIK
# ══════════════════════════════════════════════════════════════
elif "Kategori Spesifik" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#a78bfa,#7c3aed)'>🏷️</div>
        <div><div class='sec-title'>Analisis Nutrisi per Kategori Spesifik</div>
        <div class='sec-sub'>8 kategori: Nasi, Masakan, Lauk, Sayur, Buah, Snack, Minuman, Others</div></div>
    </div>""", unsafe_allow_html=True)

    sel_nut = st.selectbox("Pilih nutrisi:", NUTRISI_COLS, format_func=lambda x: LABEL.get(x,x), key='kat_nut')

    tab1, tab2, tab3 = st.tabs(["📊 Histogram", "🎻 Violin", "🍩 Pie"])

    with tab1:
        agg = df.groupby('kategori_spesifik')[sel_nut].sum().reset_index()
        agg.columns = ['kategori','total']
        fig_bar = go.Figure(go.Bar(
            x=agg['kategori'], y=agg['total'],
            marker=dict(color=PALETTE[:len(agg)], opacity=.85),
            text=[f"{v:.0f}" for v in agg['total']],
            textposition='outside', textfont=dict(color='#7a9ab8', size=10),
        ))
        fig_bar.update_layout(**pl(
            title=dict(text=f'Total {LABEL.get(sel_nut,sel_nut)} per Kategori Spesifik',
                       font=dict(color='#d4eaf8', size=14)),
            height=390, xaxis_title='Kategori', yaxis_title=LABEL.get(sel_nut,sel_nut),
        ))
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

    with tab2:
        df_v = df[['kategori_spesifik', sel_nut]].dropna()
        fig_vio = go.Figure()
        for i, kat in enumerate(df['kategori_spesifik'].unique()):
            vals = df_v[df_v['kategori_spesifik']==kat][sel_nut]
            if len(vals) >= 3:
                fig_vio.add_trace(go.Violin(
                    y=vals, name=kat, box_visible=True, meanline_visible=True,
                    fillcolor=PALETTE[i % len(PALETTE)], opacity=0.7,
                    line_color=PALETTE[i % len(PALETTE)],
                ))
        fig_vio.update_layout(**pl(
            title=dict(text=f'Distribusi {LABEL.get(sel_nut,sel_nut)} per Kategori',
                       font=dict(color='#d4eaf8', size=14)),
            height=400, yaxis_title=LABEL.get(sel_nut,sel_nut),
        ))
        st.plotly_chart(fig_vio, use_container_width=True, config={'displayModeBar': False})

    with tab3:
        agg2 = df.groupby('kategori_spesifik')[sel_nut].mean().reset_index()
        agg2.columns = ['kategori','mean_val']
        fig_pie = go.Figure(go.Pie(
            labels=agg2['kategori'], values=agg2['mean_val'],
            marker=dict(colors=PALETTE[:len(agg2)]),
            hole=0.42, textfont=dict(size=11),
        ))
        fig_pie.update_layout(**pl(
            title=dict(text=f'Proporsi Rata-rata {LABEL.get(sel_nut,sel_nut)} per Kategori',
                       font=dict(color='#d4eaf8', size=14)),
            height=400,
        ))
        st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})

    # Median table
    st.markdown("<div style='margin-top:20px;font-size:.82rem;color:#4a7a96;font-weight:600;margin-bottom:8px'>Statistik per Kategori</div>", unsafe_allow_html=True)
    stats = df.groupby('kategori_spesifik')[sel_nut].agg(['mean','median','std','min','max']).round(2)
    stats.columns = ['Mean','Median','Std','Min','Max']
    st.dataframe(stats, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: 17 KATEGORI MULTIHOT
# ══════════════════════════════════════════════════════════════
elif "Multihot" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#f472b6,#ec4899)'>🔖</div>
        <div><div class='sec-title'>Analisis Nutrisi · 17 Kategori Multihot</div>
        <div class='sec-sub'>Setiap makanan bisa memiliki lebih dari 1 kategori (multi-label)</div></div>
    </div>""", unsafe_allow_html=True)

    # Long format
    fitur = [c for c in NUTRISI_COLS if c != 'glikemik_indeks']
    @st.cache_data
    def make_long(df_, cat_cols_, fitur_):
        rows = []
        for cat in cat_cols_:
            sub = df_[df_[cat]==1][fitur_].copy()
            sub['kategori_multihot'] = cat.replace('_',' ').title()
            rows.append(sub)
        return pd.concat(rows, ignore_index=True)
    df_long = make_long(df, CAT_COLS, fitur)

    sel_nut2 = st.selectbox("Pilih nutrisi:", fitur, format_func=lambda x: LABEL.get(x,x), key='mh_nut')

    col_a, col_b = st.columns([3,1])
    with col_b:
        chart_type = st.radio("Tipe chart", ["Box","Violin","Bar Median"], key='mh_ct')
    with col_a:
        show_cats = st.multiselect("Filter kategori (kosong = semua):",
            [c.replace('_',' ').title() for c in CAT_COLS], key='mh_filt')

    df_plot = df_long.copy()
    if show_cats:
        df_plot = df_plot[df_plot['kategori_multihot'].isin(show_cats)]

    cats_order = df_plot.groupby('kategori_multihot')[sel_nut2].median().sort_values(ascending=False).index.tolist()

    if chart_type == "Box":
        fig_mh = go.Figure()
        for i, cat in enumerate(cats_order):
            vals = df_plot[df_plot['kategori_multihot']==cat][sel_nut2].dropna()
            if len(vals) >= 3:
                fig_mh.add_trace(go.Box(
                    y=vals, name=cat, marker_color=PALETTE[i%len(PALETTE)],
                    boxmean=True, line_color=PALETTE[i%len(PALETTE)],
                ))
    elif chart_type == "Violin":
        fig_mh = go.Figure()
        for i, cat in enumerate(cats_order):
            vals = df_plot[df_plot['kategori_multihot']==cat][sel_nut2].dropna()
            if len(vals) >= 5:
                fig_mh.add_trace(go.Violin(
                    y=vals, name=cat, box_visible=True, meanline_visible=True,
                    fillcolor=PALETTE[i%len(PALETTE)], opacity=0.7,
                    line_color=PALETTE[i%len(PALETTE)],
                ))
    else:
        med_df = df_plot.groupby('kategori_multihot')[sel_nut2].median().reindex(cats_order).reset_index()
        med_df.columns = ['kategori','median']
        fig_mh = go.Figure(go.Bar(
            x=med_df['median'], y=med_df['kategori'], orientation='h',
            marker=dict(color=PALETTE[:len(med_df)]),
            text=[f"{v:.2f}" for v in med_df['median']],
            textposition='outside', textfont=dict(color='#7a9ab8', size=10),
        ))

    fig_mh.update_layout(**pl(
        title=dict(text=f'{LABEL.get(sel_nut2,sel_nut2)} per Kategori Multihot',
                   font=dict(color='#d4eaf8', size=14)),
        height=480, yaxis_title=LABEL.get(sel_nut2,sel_nut2) if chart_type!='Bar Median' else '',
    ))
    st.plotly_chart(fig_mh, use_container_width=True, config={'displayModeBar': False})

    # Median summary table
    st.markdown("""<div class='sec-hd' style='margin-top:24px'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#34d399,#10b981)'>📋</div>
        <div><div class='sec-title'>Median Semua Nutrisi per Kategori Multihot</div></div>
    </div>""", unsafe_allow_html=True)
    summary = (df_long.groupby('kategori_multihot')[fitur]
               .median(numeric_only=True).round(2)
               .sort_values('kalori_kal', ascending=False))
    summary.columns = [LABEL.get(c,c) for c in summary.columns]
    st.dataframe(summary, use_container_width=True)

    st.markdown("""<div class='insight'>
        📌 <strong>Fast food & ultraproses kemasan</strong> cenderung memiliki kalori, lemak jenuh,
        dan sodium tertinggi. <strong>Buah & sayuran (bahan mentah)</strong> memiliki kalori rendah
        dengan serat tinggi — profil ideal untuk program prediabetes. <strong>Seafood</strong> unggul
        di protein dengan lemak relatif rendah.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
elif "Feature" in page:
    st.markdown("""<div class='sec-hd'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#fb923c,#f59e0b)'>⚙️</div>
        <div><div class='sec-title'>Feature Engineering</div>
        <div class='sec-sub'>Net Carbo, komponen lemak, & scatter antar nutrisi</div></div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        # Net Carbo distribution
        fig_nc = go.Figure()
        nc = df['net_carbo_g'].dropna()
        counts, edges = np.histogram(nc.clip(upper=nc.quantile(.99)), bins=40)
        fig_nc.add_trace(go.Bar(
            x=edges[:-1], y=counts, width=np.diff(edges),
            marker=dict(color='#10b981', opacity=0.75), name='Frekuensi',
        ))
        from scipy.stats import gaussian_kde
        kde_x = np.linspace(nc.min(), nc.quantile(.99), 200)
        kde_y = gaussian_kde(nc)(kde_x)
        fig_nc.add_trace(go.Scatter(
            x=kde_x, y=kde_y * counts.max()/kde_y.max(),
            mode='lines', line=dict(color='#34d399', width=2.5), name='KDE',
        ))
        fig_nc.update_layout(**pl(
            title=dict(text='Distribusi Net Carbo (Karb − Serat)',
                       font=dict(color='#d4eaf8', size=13)),
            height=320, xaxis_title='Net Carbo (g)', yaxis_title='Frekuensi',
        ))
        st.plotly_chart(fig_nc, use_container_width=True, config={'displayModeBar': False})

    with c2:
        # Komponen lemak stacked
        lem_cols = ['lemak_jenuh_g','lemak_trans_g','lemak_tak_jenuh_tunggal_g','lemak_tak_jenuh_ganda_g']
        lem_labels = ['Lemak Jenuh','Lemak Trans','MUFA','PUFA']
        lem_agg = df.groupby('kategori_spesifik')[lem_cols].mean().reset_index()
        fig_stk = go.Figure()
        for col, lbl, clr in zip(lem_cols, lem_labels, ['#f87171','#fb923c','#60a5fa','#34d399']):
            fig_stk.add_trace(go.Bar(
                name=lbl, x=lem_agg['kategori_spesifik'], y=lem_agg[col], marker_color=clr,
            ))
        fig_stk.update_layout(**pl(
            title=dict(text='Komposisi Lemak per Kategori (Rata-rata)',
                       font=dict(color='#d4eaf8', size=13)),
            barmode='stack', height=320,
            xaxis=dict(tickangle=-30, tickfont=dict(size=9), gridcolor='#0f2035'),
        ))
        st.plotly_chart(fig_stk, use_container_width=True, config={'displayModeBar': False})

    # Selisih lemak
    st.markdown("""<div class='sec-hd' style='margin-top:20px'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#a78bfa,#7c3aed)'>🔍</div>
        <div><div class='sec-title'>Selisih Lemak Total vs Komponen</div>
        <div class='sec-sub'>lemak_g − (jenuh + trans + MUFA + PUFA) — idealnya mendekati 0</div></div>
    </div>""", unsafe_allow_html=True)

    df['lemak_sum'] = (df['lemak_jenuh_g'].fillna(0) + df['lemak_trans_g'].fillna(0) +
                       df['lemak_tak_jenuh_tunggal_g'].fillna(0) + df['lemak_tak_jenuh_ganda_g'].fillna(0))
    df['selisih_lemak'] = df['lemak_g'] - df['lemak_sum']

    selisih = df['selisih_lemak'].dropna()
    counts2, edges2 = np.histogram(selisih.clip(lower=selisih.quantile(.01), upper=selisih.quantile(.99)), bins=50)
    fig_sel = go.Figure()
    fig_sel.add_trace(go.Bar(
        x=edges2[:-1], y=counts2, width=np.diff(edges2),
        marker=dict(color='#a78bfa', opacity=0.75), name='Frekuensi',
    ))
    fig_sel.add_vline(x=0, line_dash='dash', line_color='#f87171',
                      annotation_text='Selisih = 0', annotation_font_color='#f87171')
    fig_sel.update_layout(**pl(
        title=dict(text='Distribusi Selisih Lemak Total − Komponen',
                   font=dict(color='#d4eaf8', size=13)),
        height=320, xaxis_title='Selisih (g)', yaxis_title='Frekuensi',
    ))
    st.plotly_chart(fig_sel, use_container_width=True, config={'displayModeBar': False})

    st.markdown(f"""<div class='insight'>
        ⚙️ <strong>Net Carbo</strong> = Karbohidrat − Serat, mencerminkan karbohidrat yang benar-benar
        diserap tubuh dan relevan untuk estimasi glikemik. Rata-rata Net Carbo:
        <strong>{df['net_carbo_g'].mean():.1f} g</strong>.<br><br>
        <strong>Selisih Lemak</strong> seharusnya mendekati 0. Nilai yang jauh dari 0 menandakan
        inkonsistensi data (ada komponen lemak yang tidak tercatat atau melebihi total).
    </div>""", unsafe_allow_html=True)

    # Scatter interaktif
    st.markdown("""<div class='sec-hd' style='margin-top:24px'>
        <div class='sec-dot' style='background:linear-gradient(135deg,#34d399,#10b981)'>📍</div>
        <div><div class='sec-title'>Scatter Plot Antar Nutrisi</div></div>
    </div>""", unsafe_allow_html=True)

    sc1, sc2, sc3 = st.columns([2,2,1])
    with sc1:
        x_ax = st.selectbox("Sumbu X:", NUTRISI_COLS, index=0, format_func=lambda x: LABEL.get(x,x))
    with sc2:
        y_ax = st.selectbox("Sumbu Y:", NUTRISI_COLS, index=5, format_func=lambda x: LABEL.get(x,x))
    with sc3:
        color_by = st.selectbox("Warna:", ['kategori_spesifik']+CAT_COLS, index=0)

    df_sc = df[[x_ax, y_ax, color_by]].dropna()
    fig_sc = px.scatter(df_sc, x=x_ax, y=y_ax, color=color_by,
                        color_discrete_sequence=PALETTE,
                        opacity=0.72, labels={x_ax: LABEL.get(x_ax,x_ax), y_ax: LABEL.get(y_ax,y_ax)})
    fig_sc.update_layout(**pl(
        title=dict(text=f'{LABEL.get(x_ax,x_ax)} vs {LABEL.get(y_ax,y_ax)}',
                   font=dict(color='#d4eaf8', size=13)),
        height=420,
    ))
    st.plotly_chart(fig_sc, use_container_width=True, config={'displayModeBar': False})


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("<hr style='border-color:#0f2035;margin:40px 0 14px'>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;font-size:.75rem;color:#1b3050;padding-bottom:16px'>
    Prediabeat · EDA Nutrisi Dashboard · PRSDI BRIN — ITERA · MBKM 2024
</div>""", unsafe_allow_html=True)
