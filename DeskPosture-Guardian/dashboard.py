"""
DeskPosture Guardian - Interactive Ergonomics Dashboard
Streamlit tabanlı gerçek zamanlı oturma analitiği, omurga sağlığı puanı,
Autoencoder anomali trendi ve akıllı çalışma alışkanlığı paneli.
"""

import os
import sys
import time
import json
import subprocess
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# Streamlit Sayfa Yapılandırması
st.set_page_config(
    page_title="DeskPosture Ergonomi Paneli",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Özel Modern CSS Stilleri
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-good {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-bad {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

LOG_FILE = os.path.join(os.path.dirname(__file__), "data", "posture_history.json")
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "configs", "config.yaml")
CALIB_FILE = os.path.join(os.path.dirname(__file__), "configs", "calibration.json")

def load_data():
    """Kayıtlı duruş verilerini okur ve pandas DataFrame'e dönüştürür."""
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame()
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
        return df
    except Exception:
        return pd.DataFrame()

# -------------------------------------------------------------
# YAN MENÜ (SIDEBAR) & KONTROL MERKEZİ
# -------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/isometric/100/ergonomic-chair.png", width=70)
st.sidebar.title("DeskPosture Kontrol")

# Canlı Otomatik Yenileme
auto_refresh = st.sidebar.checkbox("🔄 Canlı Otomatik Yenileme", value=True)
refresh_interval = 5
if auto_refresh:
    refresh_interval = st.sidebar.slider("Yenileme Aralığı (Saniye)", min_value=2, max_value=20, value=5)

# Zaman Aralığı Filtresi
time_filter = st.sidebar.selectbox(
    "⏱️ Zaman Dilimi",
    ["Tüm Kayıtlar", "Son 15 Dakika", "Son 1 Saat", "Bugün"]
)

st.sidebar.divider()

# Hızlı İşlem Düğmeleri
st.sidebar.subheader("🚀 Hızlı Başlatıcı")
col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    if st.button("🎥 Canlı HUD", use_container_width=True):
        main_py = os.path.join(os.path.dirname(__file__), "main.py")
        subprocess.Popen([sys.executable, main_py, "--live"])
        st.sidebar.success("Kamera açıldı!")
with col_s2:
    if st.button("🎯 Kalibre Et", use_container_width=True):
        calib_py = os.path.join(os.path.dirname(__file__), "calibrate.py")
        subprocess.Popen([sys.executable, calib_py])
        st.sidebar.success("Kalibrasyon açıldı!")

st.sidebar.divider()

# Model Bilgisi
st.sidebar.subheader("🧠 Model Mimarisi")
st.sidebar.caption("• **İskelet Algılayıcı:** MediaPipe Pose Lite\n• **Sınıflandırıcı:** PostureMLP (%100 Val)\n• **Anomali Dedektörü:** PostureAutoencoder (MSE)")

# -------------------------------------------------------------
# VERİ YÜKLEME VE FİLTRELEME
# -------------------------------------------------------------
df_raw = load_data()

# Başlık Bölümü
st.markdown('<div class="main-header">🪑 DeskPosture & Focus Guardian</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Masaüstü Canlı Duruş, Omurga Sağlığı ve Derin Öğrenme Ergonomi Analitiği</div>', unsafe_allow_html=True)

if df_raw.empty:
    st.info("ℹ️ Henüz kaydedilmiş oturma verisi bulunmuyor. `ARKA_PLANDA_BASLAT.bat` veya `CANLI_TAKIP_BASLAT.bat` çalışırken ölçümler buraya otomatik olarak düşecektir.")
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()
    st.stop()

# Zaman Filtresini Uygula
now_ts = time.time()
df = df_raw.copy()

if time_filter == "Son 15 Dakika":
    df = df[df["timestamp"] >= (now_ts - 15 * 60)]
elif time_filter == "Son 1 Saat":
    df = df[df["timestamp"] >= (now_ts - 60 * 60)]
elif time_filter == "Bugün":
    today_start = pd.Timestamp.now().normalize()
    df = df[df["datetime"] >= today_start]

if df.empty:
    st.warning(f"⚠️ '{time_filter}' diliminde henüz kayıt bulunmuyor. Sol menüden 'Tüm Kayıtlar' seçeneğine dönebilirsiniz.")
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()
    st.stop()

# -------------------------------------------------------------
# TEMEL METRİKLER VE ERGONOMİ PUANI HESABI
# -------------------------------------------------------------
total_checks = len(df)
active_df = df[df["class"] != "no_person"]
total_active = len(active_df)

good_count = (df["class"] == "good_posture").sum()
slouch_count = (df["class"] == "slouching").sum()
lean_count = (df["class"] == "leaning").sum()
away_count = (df["class"] == "no_person").sum()

# Ergonomi Sağlık Puanı (0 - 100)
# Dik duruş oranı + Anomali skoru düşüklüğü
if total_active > 0:
    active_good_ratio = (good_count / total_active) * 100.0
    avg_anomaly = active_df["anomaly_score"].mean()
    # Puan hesabı: İyi oran (%75) + Anomali cezası (max %25)
    anomaly_penalty = min(25.0, avg_anomaly * 5.0)
    health_score = int(np.clip(active_good_ratio * 0.75 + (25.0 - anomaly_penalty), 0, 100))
else:
    active_good_ratio = 100.0
    avg_anomaly = 0.0
    health_score = 100

# Tahmini aktif süre (yaklaşık her kayıt 2-3 saniye)
estimated_work_min = int(total_active * 2.5 / 60)
avg_conf = df["confidence"].mean() * 100.0

# Üst Metrik Kartları
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    if health_score >= 85:
        score_status = "🏆 Mükemmel"
        delta_color = "normal"
    elif health_score >= 70:
        score_status = "🟢 Sağlıklı"
        delta_color = "normal"
    elif health_score >= 50:
        score_status = "🟡 Geliştirilmeli"
        delta_color = "inverse"
    else:
        score_status = "🚨 Yüksek Risk"
        delta_color = "inverse"
    st.metric(
        label="🎯 Ergonomi Sağlık Puanı",
        value=f"{health_score}/100",
        delta=f"{score_status} (%{active_good_ratio:.0f} Dik)",
        delta_color=delta_color
    )

with kpi2:
    st.metric(
        label="🟢 Dik Oturuş Oranı",
        value=f"%{active_good_ratio:.1f}",
        delta=f"{active_good_ratio - 75.0:+.1f}% (Hedef: %75)"
    )

with kpi3:
    st.metric(
        label="⏱️ Aktif Masa Başı Süresi",
        value=f"~{estimated_work_min} dakika",
        delta=f"{total_checks} ölçüm yapıldı"
    )

with kpi4:
    st.metric(
        label="🧠 Model Güven Ortalaması",
        value=f"%{avg_conf:.1f}",
        delta=f"Anomali Ort: {avg_anomaly:.2f}"
    )

st.divider()

# -------------------------------------------------------------
# ÇOKLU SEKME (TABS) DÜZENİ
# -------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Duruş Analitiği", "📈 Autoencoder Anomali Trendi (Bölüm 7)", "📋 Detaylı Günlük & İndir"])

# -------------------------------------------------------------
# TAB 1: DURUŞ ANALİTİĞİ
# -------------------------------------------------------------
with tab1:
    g_col1, g_col2 = st.columns([1, 1])

    with g_col1:
        st.subheader("🥧 Duruş Dağılımı")
        labels = []
        sizes = []
        colors = []
        color_palette = {
            "good_posture": ("Dik & Dengeli", "#2ecc71"),
            "slouching":    ("Kambur (Slouch)", "#e74c3c"),
            "leaning":      ("Yana Eğik (Lean)", "#f39c12"),
            "no_person":    ("Masada Yok", "#95a5a6")
        }

        counts = df["class"].value_counts()
        for k, (human_label, hex_color) in color_palette.items():
            if k in counts and counts[k] > 0:
                labels.append(human_label)
                sizes.append(counts[k])
                colors.append(hex_color)

        if sizes:
            fig, ax = plt.subplots(figsize=(6, 5))
            wedges, texts, autotexts = ax.pie(
                sizes,
                labels=labels,
                autopct="%1.1f%%",
                startangle=140,
                colors=colors,
                pctdistance=0.75,
                wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
            )
            for at in autotexts:
                at.set_color("white")
                at.set_weight("bold")
            ax.axis("equal")
            st.pyplot(fig)

    with g_col2:
        st.subheader("📊 Sayısal Duruş Dağılımı")
        stat_data = {
            "Duruş Durumu": ["🟢 Dik & Doğru", "🔴 Kambur (Slouching)", "🟠 Yana Eğik (Leaning)", "⚪ Masada Yok"],
            "Ölçüm Sayısı": [good_count, slouch_count, lean_count, away_count],
            "Oran": [
                f"%{(good_count / total_checks)*100:.1f}",
                f"%{(slouch_count / total_checks)*100:.1f}",
                f"%{(lean_count / total_checks)*100:.1f}",
                f"%{(away_count / total_checks)*100:.1f}"
            ]
        }
        st.dataframe(pd.DataFrame(stat_data), use_container_width=True, hide_index=True)

        st.subheader("💡 Akıllı Ergonomi Tavsiyesi")
        if active_good_ratio >= 80:
            st.success("🌟 **Mükemmel Çalışma Disiplini:** Omurganızı son derece dengeli ve dik tutuyorsunuz. Bu formu koruyun!")
        elif active_good_ratio >= 60:
            st.warning("⚠️ **Kamburlaşma Eğilimi:** Zaman zaman başınız öne ve aşağı düşüyor. Ekran yüksekliğini göz hizasına getirmeyi deneyin.")
        else:
            st.error("🚨 **Yüksek Ergonomik Risk:** Oturma duruşunuz sık sık bozuluyor. Sırtınızı koltuğunuza yaslayın ve 5 dakikalık mola verin.")

        st.info("📌 **20-20-20 Kuralı:** Her 20 dakikada bir, 20 saniye boyunca 6 metre uzağa bakarak boyun ve göz kaslarınızı dinlendirin.")

# -------------------------------------------------------------
# TAB 2: AUTOENCODER ANOMALİ TRENDİ
# -------------------------------------------------------------
with tab2:
    st.subheader("📈 Autoencoder Rekonstrüksiyon Anomali Skoru Eğilimi")
    st.caption("DATAI Team Kursu Bölüm 7 (Autoencoders ile Anomali Tespiti) prensibi: İdeal dik duruşta kayıp düşüktür; omurga eğildikçe MSE anomali skoru fırlar.")

    if not active_df.empty:
        chart_data = active_df.set_index("datetime")[["anomaly_score"]]
        # Hareketli ortalama ekle
        chart_data["Hareketli Ortalama (5)"] = chart_data["anomaly_score"].rolling(5, min_periods=1).mean()
        st.line_chart(chart_data)

        # Anomali İstatistikleri
        a_col1, a_col2, a_col3 = st.columns(3)
        with a_col1:
            st.metric("Minimum Anomali", f"{active_df['anomaly_score'].min():.3f} (İdeal)")
        with a_col2:
            st.metric("Ortalama Anomali", f"{active_df['anomaly_score'].mean():.3f}")
        with a_col3:
            st.metric("Maksimum Anomali", f"{active_df['anomaly_score'].max():.3f} (Bozulma Tepe)")

    with st.expander("ℹ️ Derin Öğrenme & Autoencoder Çalışma Prensibi"):
        st.markdown("""
        **Kursta Neler Öğrendik ve Bu Projede Nasıl Kullandık?**
        - **Encoder:** Kullanıcının 6 boyutlu biyomekanik duruş vektörünü 2 boyutlu darboğaza (latent space) sıkıştırır.
        - **Decoder:** Darboğazdan ideal dik oturuş özniteliklerini yeniden üretir (reconstruction).
        - **Anomali Skoru:** $MSE = \\frac{1}{D} \\sum (x_i - \\hat{x}_i)^2$.
        - Kullanıcı dik oturduğunda Oto-Kodlayıcı vektörü kolayca yeniden oluşturur ($MSE < 0.5$).
        - Kullanıcı kamburlaştığında veya yana eğildiğinde latent space bu anormal durumu tanıyamaz ve rekonstrüksiyon hatası ($MSE > 2.0$) ani bir tepe noktası yapar.
        """)

# -------------------------------------------------------------
# TAB 3: DETAYLI GÜNLÜK & DIŞA AKTARMA
# -------------------------------------------------------------
with tab3:
    st.subheader("📋 Tespit Kayıtları Günlüğü")
    show_df = df[["readable_time", "class", "confidence", "anomaly_score", "is_bad"]].copy()
    show_df.columns = ["Zaman", "Duruş Sınıfı", "Güven Skoru", "Anomali Skoru", "Bozuk Duruş Mu?"]
    st.dataframe(show_df.tail(50), use_container_width=True, hide_index=True)

    d_col1, d_col2, d_col3 = st.columns([1, 1, 2])

    with d_col1:
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 CSV Olarak İndir",
            data=csv_data,
            file_name=f"deskposture_data_{time.strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d_col2:
        json_data = df.to_json(orient="records", indent=2)
        st.download_button(
            label="📥 JSON Olarak İndir",
            data=json_data,
            file_name=f"deskposture_data_{time.strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )

    with d_col3:
        if st.button("🗑️ Günlük Kayıtları Temizle (Reset)", use_container_width=True):
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                json.dump([], f)
            st.success("Tüm oturma geçmişi temizlendi! Sayfa yenileniyor...")
            time.sleep(1)
            st.rerun()

# -------------------------------------------------------------
# OTOMATİK YENİLEME DÖNGÜSÜ
# -------------------------------------------------------------
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
