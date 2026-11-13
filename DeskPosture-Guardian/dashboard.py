"""
DeskPosture Guardian - Interactive Ergonomics Dashboard
SQLite tabanlı gerçek zamanlı oturma analitiği, 7 günlük trend, omurga sağlığı skoru,
Autoencoder anomali grafiği ve canlı ayar yönetimi paneli.
"""

from datetime import datetime, timedelta
import os
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "configs", "config.yaml")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from storage import PostureStorage


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_config(cfg):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

st.set_page_config(
    page_title="DeskPosture Ergonomi Paneli",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #64748b;
        margin-bottom: 1.2rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_storage():
    cfg = load_config()
    db_rel = cfg.get("paths", {}).get("db_file", "data/posture_history.db")
    json_rel = cfg.get("paths", {}).get("log_file", "data/posture_history.json")
    return PostureStorage(
        db_path=os.path.join(BASE_DIR, db_rel),
        legacy_json_path=os.path.join(BASE_DIR, json_rel),
    )


storage = get_storage()

# -------------------------------------------------------------
# YAN MENÜ (SIDEBAR)
# -------------------------------------------------------------
st.sidebar.markdown("## 🪑 DeskPosture Kontrol")

auto_refresh = st.sidebar.checkbox("🔄 Canlı Otomatik Yenileme", value=True)
refresh_interval = 5
if auto_refresh:
    refresh_interval = st.sidebar.slider("Yenileme Aralığı (Saniye)", min_value=2, max_value=30, value=5)

time_filter = st.sidebar.selectbox(
    "⏱️ Zaman Dilimi",
    ["Bugün", "Son 15 Dakika", "Son 1 Saat", "Son 7 Gün", "Tüm Kayıtlar"],
)

st.sidebar.divider()
st.sidebar.subheader("🚀 Hızlı Başlatıcı")
col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    if st.button("🎥 Canlı HUD", width="stretch"):
        main_py = os.path.join(BASE_DIR, "main.py")
        subprocess.Popen([sys.executable, main_py, "--live"])
        st.sidebar.info("Canlı kamera komutu gönderildi. (Arka plan servisi açıksa tepsi menüsünü kullanın.)")
with col_s2:
    if st.button("🎯 Kalibre Et", width="stretch"):
        calib_py = os.path.join(BASE_DIR, "calibrate.py")
        subprocess.Popen([sys.executable, calib_py])
        st.sidebar.info("Kalibrasyon komutu gönderildi.")

st.sidebar.divider()
st.sidebar.subheader("🧠 Model Mimarisi")
st.sidebar.caption(
    "• **İskelet:** MediaPipe Pose Lite\n"
    "• **Sınıflandırıcı:** PostureMLP (Normalize Z-Score)\n"
    "• **Anomali:** PostureAutoencoder (MSE)\n"
    "• **Depolama:** SQLite WAL (Günlük Geçmiş)"
)

# -------------------------------------------------------------
# BAŞLIK
# -------------------------------------------------------------
st.markdown('<div class="main-header">🪑 DeskPosture & Focus Guardian</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Masaüstü Canlı Duruş, Omurga Sağlığı ve Derin Öğrenme Ergonomi Analitiği</div>',
    unsafe_allow_html=True,
)


def _filter_dataframe(filter_label):
    now_ts = time.time()
    if filter_label == "Son 15 Dakika":
        return storage.query_dataframe(since_ts=now_ts - 15 * 60)
    if filter_label == "Son 1 Saat":
        return storage.query_dataframe(since_ts=now_ts - 60 * 60)
    if filter_label == "Bugün":
        return storage.query_dataframe(local_date=datetime.now().strftime("%Y-%m-%d"))
    if filter_label == "Son 7 Gün":
        since = (datetime.now() - timedelta(days=7)).timestamp()
        return storage.query_dataframe(since_ts=since)
    return storage.query_dataframe()


def render_analytics():
    df = _filter_dataframe(time_filter)

    if df.empty:
        st.info(
            f"ℹ️ '{time_filter}' diliminde henüz ölçüm kaydı bulunmuyor. "
            "`ARKA_PLANDA_BASLAT.bat` veya `CANLI_TAKIP_BASLAT.bat` çalışırken ölçümler buraya otomatik düşecektir."
        )
        return

    active_df = df[df["class"] != "no_person"]
    total_active_sec = float(active_df["duration_sec"].sum()) if not active_df.empty else 0.0
    good_sec = float(df.loc[df["class"] == "good_posture", "duration_sec"].sum())
    slouch_sec = float(df.loc[df["class"] == "slouching", "duration_sec"].sum())
    lean_sec = float(df.loc[df["class"] == "leaning", "duration_sec"].sum())
    away_sec = float(df.loc[df["class"] == "no_person", "duration_sec"].sum())

    if total_active_sec > 0:
        active_good_ratio = (good_sec / total_active_sec) * 100.0
        avg_anomaly = float(active_df["anomaly_score"].mean())
        anomaly_penalty = min(25.0, avg_anomaly * 5.0)
        health_score = int(np.clip(active_good_ratio * 0.75 + (25.0 - anomaly_penalty), 0, 100))
    else:
        active_good_ratio = 100.0
        avg_anomaly = 0.0
        health_score = 100

    active_minutes = total_active_sec / 60.0
    avg_conf = float(df["confidence"].mean()) * 100.0

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        if health_score >= 85:
            score_status, delta_color = "🏆 Mükemmel", "normal"
        elif health_score >= 70:
            score_status, delta_color = "🟢 Sağlıklı", "normal"
        elif health_score >= 50:
            score_status, delta_color = "🟡 Geliştirilmeli", "inverse"
        else:
            score_status, delta_color = "🚨 Yüksek Risk", "inverse"
        st.metric(
            label="🎯 Ergonomi Sağlık Puanı",
            value=f"{health_score}/100",
            delta=f"{score_status} (%{active_good_ratio:.0f} Dik)",
            delta_color=delta_color,
        )

    with kpi2:
        st.metric(
            label="🟢 Dik Oturuş Oranı",
            value=f"%{active_good_ratio:.1f}",
            delta=f"{active_good_ratio - 75.0:+.1f}% (Hedef: %75)",
        )

    with kpi3:
        st.metric(
            label="⏱️ Aktif Masa Başı Süresi",
            value=f"{active_minutes:.1f} dk",
            delta=f"{len(df)} kayıt",
        )

    with kpi4:
        st.metric(
            label="🧠 Model Güven Ortalaması",
            value=f"%{avg_conf:.1f}",
            delta=f"Anomali Ort: {avg_anomaly:.3f}",
        )

    st.divider()

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Duruş Analitiği",
            "📈 Autoencoder Anomali & Trend",
            "📋 Kayıtlar & Dışa Aktar",
        ]
    )

    with tab1:
        g_col1, g_col2 = st.columns([1, 1])

        with g_col1:
            st.subheader("🥧 Süre Bazlı Duruş Dağılımı")
            palette = {
                "good_posture": ("Dik & Dengeli", "#22c55e", good_sec),
                "slouching": ("Kambur (Slouch)", "#ef4444", slouch_sec),
                "leaning": ("Yana Eğik (Lean)", "#f59e0b", lean_sec),
                "no_person": ("Masada Yok", "#94a3b8", away_sec),
            }
            labels, sizes, colors = [], [], []
            for label_txt, hex_c, sec_val in palette.values():
                if sec_val > 0.1:
                    labels.append(label_txt)
                    sizes.append(sec_val)
                    colors.append(hex_c)

            if sizes:
                fig, ax = plt.subplots(figsize=(5.5, 4.5))
                _, _, autotexts = ax.pie(
                    sizes,
                    labels=labels,
                    autopct="%1.1f%%",
                    startangle=140,
                    colors=colors,
                    pctdistance=0.75,
                    wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
                )
                for at in autotexts:
                    at.set_color("white")
                    at.set_weight("bold")
                ax.axis("equal")
                st.pyplot(fig)
                plt.close(fig)

        with g_col2:
            st.subheader("📊 Süre ve Oran Özeti")
            total_all_sec = max(0.1, good_sec + slouch_sec + lean_sec + away_sec)
            stat_df = pd.DataFrame(
                {
                    "Duruş Durumu": ["🟢 Dik & Doğru", "🔴 Kambur", "🟠 Yana Eğik", "⚪ Masada Yok"],
                    "Süre (dk)": [
                        round(good_sec / 60.0, 1),
                        round(slouch_sec / 60.0, 1),
                        round(lean_sec / 60.0, 1),
                        round(away_sec / 60.0, 1),
                    ],
                    "Oran": [
                        f"%{(good_sec / total_all_sec) * 100:.1f}",
                        f"%{(slouch_sec / total_all_sec) * 100:.1f}",
                        f"%{(lean_sec / total_all_sec) * 100:.1f}",
                        f"%{(away_sec / total_all_sec) * 100:.1f}",
                    ],
                }
            )
            st.dataframe(stat_df, width="stretch", hide_index=True)

            st.subheader("💡 Akıllı Ergonomi Tavsiyesi")
            if active_good_ratio >= 80:
                st.success("🌟 **Harika Form:** Omurganızı son derece dengeli ve dik tutuyorsunuz.")
            elif active_good_ratio >= 60:
                st.warning("⚠️ **Kamburlaşma Eğilimi:** Ekran üst kenarını göz hizanıza yaklaştırmayı deneyin.")
            else:
                st.error("🚨 **Yüksek Ergonomik Risk:** Sırtınızı koltuğunuza yaslayıp kısa bir esneme molası verin.")

            st.info("📌 **20-20-20 Kuralı:** Her 20 dakikada bir 20 saniye boyunca 6 metre uzağa bakarak göz ve boyun kaslarınızı dinlendirin.")

        # 7 Günlük Özet Trend
        daily_df = storage.get_daily_summary(days=7)
        if not daily_df.empty and len(daily_df) > 1:
            st.divider()
            st.subheader("📅 Son 7 Günlük Dik Oturuş (%) Trendi")
            st.bar_chart(daily_df.set_index("local_date")[["good_pct"]])

    with tab2:
        st.subheader("📈 Autoencoder Rekonstrüksiyon Anomali Skoru Eğilimi")
        st.caption(
            "İdeal dik duruşta rekonstrüksiyon hatası (MSE) düşüktür (~0.06 - 0.30); "
            "omurga eğildikçe anomali skoru yükselir."
        )
        if not active_df.empty:
            chart_data = active_df.set_index("datetime")[["anomaly_score"]].copy()
            chart_data["Hareketli Ortalama (5)"] = chart_data["anomaly_score"].rolling(5, min_periods=1).mean()
            st.line_chart(chart_data)

            a_col1, a_col2, a_col3 = st.columns(3)
            a_col1.metric("Minimum Anomali", f"{active_df['anomaly_score'].min():.3f}")
            a_col2.metric("Ortalama Anomali", f"{active_df['anomaly_score'].mean():.3f}")
            a_col3.metric("Maksimum Anomali", f"{active_df['anomaly_score'].max():.3f}")

    with tab3:
        st.subheader("📋 Tespit Kayıtları Günlüğü")
        show_df = df[["readable_time", "class", "confidence", "anomaly_score", "duration_sec", "is_bad"]].copy()
        show_df.columns = ["Zaman", "Duruş Sınıfı", "Güven", "Anomali", "Süre (sn)", "Bozuk Mu?"]
        st.dataframe(show_df.tail(100).iloc[::-1], width="stretch", hide_index=True)

        d_col1, d_col2, d_col3 = st.columns([1, 1, 2])
        with d_col1:
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 CSV İndir",
                data=csv_data,
                file_name=f"deskposture_data_{time.strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with d_col2:
            json_data = df.to_json(orient="records", indent=2, date_format="iso")
            st.download_button(
                label="📥 JSON İndir",
                data=json_data,
                file_name=f"deskposture_data_{time.strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                width="stretch",
            )
        with d_col3:
            if st.button("🗑️ Tüm Geçmişi Temizle", width="stretch"):
                storage.clear_all()
                st.success("Tüm oturma geçmişi temizlendi!")
                time.sleep(0.5)
                st.rerun()

def _render_settings_tab():
    st.subheader("⚙️ Günlük Kullanım ve Hassasiyet Ayarları")
    st.caption("Kaydettiğiniz ayarlar arka planda çalışan DeskPosture servisine otomatik olarak yansır.")

    cfg = load_config()
    cam = cfg.setdefault("camera", {})
    ergo = cfg.setdefault("ergonomics", {})
    decision = cfg.setdefault("decision", {})
    breaks = cfg.setdefault("breaks", {})
    alerts = cfg.setdefault("alerts", {})

    with st.form("settings_form"):
        c1, c2 = st.columns(2)
        with c1:
            cam_idx = st.number_input("Kamera Cihaz ID", min_value=0, max_value=5, value=int(cam.get("device_index", 0)))
            mirror = st.checkbox("Canlı Önizlemede Ayna Modu", value=bool(cam.get("mirror_preview", True)))
            slouch_tol = st.slider(
                "Kamburluk Toleransı (Düşük = Daha Toleranslı, Yüksek = Daha Hassas)",
                min_value=0.55,
                max_value=0.88,
                value=float(ergo.get("slouch_tolerance_ratio", 0.72)),
                step=0.02,
            )
            tilt_thresh = st.slider(
                "Omuz Yana Eğilme Eşiği (Derece)",
                min_value=8.0,
                max_value=22.0,
                value=float(ergo.get("shoulder_tilt_threshold_deg", 12.5)),
                step=0.5,
            )

        with c2:
            sustained_sec = st.slider(
                "Uyarı Öncesi Bekleme Penceresi (Saniye)",
                min_value=3.0,
                max_value=25.0,
                value=float(decision.get("sustained_bad_seconds", 8.0)),
                step=1.0,
            )
            cooldown_sec = st.slider(
                "İki Uyarı Arası Bekleme (Saniye)",
                min_value=15,
                max_value=180,
                value=int(decision.get("cooldown_seconds", 45)),
                step=5,
            )
            enable_sound = st.checkbox("Sesli Uyarı (Nazik Ton)", value=bool(alerts.get("enable_sound", True)))
            enable_toast = st.checkbox("Windows Masaüstü Bildirimi", value=bool(alerts.get("enable_toast", True)))
            enable_breaks = st.checkbox("20-20-20 Mola Hatırlatıcısı", value=bool(breaks.get("enable_break_reminder", True)))
            break_min = st.number_input(
                "Mola Hatırlatma Aralığı (Dakika)",
                min_value=5,
                max_value=90,
                value=int(breaks.get("eye_break_interval_minutes", 20)),
            )

        if st.form_submit_button("💾 Ayarları Kaydet", type="primary"):
            cam["device_index"] = int(cam_idx)
            cam["mirror_preview"] = bool(mirror)
            ergo["slouch_tolerance_ratio"] = float(slouch_tol)
            ergo["shoulder_tilt_threshold_deg"] = float(tilt_thresh)
            decision["sustained_bad_seconds"] = float(sustained_sec)
            decision["cooldown_seconds"] = int(cooldown_sec)
            alerts["enable_sound"] = bool(enable_sound)
            alerts["enable_toast"] = bool(enable_toast)
            breaks["enable_break_reminder"] = bool(enable_breaks)
            breaks["eye_break_interval_minutes"] = int(break_min)
            save_config(cfg)
            st.success("✅ Ayarlar kaydedildi! Çalışan arka plan servisi değişiklikleri anında uygulayacak.")


page_view = st.radio(
    "Görünüm",
    ["📊 Canlı Analitik", "⚙️ Ayarlar"],
    horizontal=True,
    label_visibility="collapsed",
)

if page_view == "⚙️ Ayarlar":
    _render_settings_tab()
elif auto_refresh:
    @st.fragment(run_every=refresh_interval)
    def _live_fragment():
        render_analytics()

    _live_fragment()
else:
    render_analytics()
