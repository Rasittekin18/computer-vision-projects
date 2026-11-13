"""
DeskPosture Guardian - SQLite Posture History Storage
Thread-safe & process-safe WAL SQLite depolama katmanı.
Eski posture_history.json kayıtlarını ilk çalıştırmada otomatik olarak içe aktarır.
"""

import os
import json
import time
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
import pandas as pd


class PostureStorage:
    """Ergonomi geçmişi için kalıcı, eşzamanlı erişime uygun SQLite yöneticisi."""

    def __init__(self, db_path=None, legacy_json_path=None):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.db_path = db_path or os.path.join(base_dir, "data", "posture_history.db")
        self.legacy_json_path = legacy_json_path or os.path.join(base_dir, "data", "posture_history.json")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        self._migrate_legacy_json()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS posture_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        readable_time TEXT NOT NULL,
                        local_date TEXT NOT NULL,
                        posture_class TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        anomaly_score REAL NOT NULL,
                        is_bad INTEGER NOT NULL,
                        duration_sec REAL NOT NULL DEFAULT 5.0
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_posture_logs_ts ON posture_logs(timestamp);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_posture_logs_date ON posture_logs(local_date);"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS app_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    """
                )
                conn.commit()

    def _migrate_legacy_json(self):
        """Eski JSON dosyasındaki kayıtları bir defalığına SQLite veritabanına taşır."""
        if not os.path.exists(self.legacy_json_path):
            return
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("SELECT value FROM app_meta WHERE key = 'legacy_json_migrated'")
                if cur.fetchone() is not None:
                    return
                try:
                    with open(self.legacy_json_path, "r", encoding="utf-8") as f:
                        records = json.load(f)
                except Exception:
                    records = []

                if isinstance(records, list) and records:
                    rows = []
                    for r in records:
                        ts = float(r.get("timestamp", time.time()))
                        dt_local = datetime.fromtimestamp(ts)
                        readable = r.get("readable_time") or dt_local.strftime("%Y-%m-%d %H:%M:%S")
                        local_date = readable[:10]
                        rows.append((
                            ts,
                            readable,
                            local_date,
                            str(r.get("class", "good_posture")),
                            float(r.get("confidence", 0.9)),
                            float(r.get("anomaly_score", 0.0)),
                            1 if r.get("is_bad", False) else 0,
                            float(r.get("duration_sec", 2.5)),
                        ))
                    conn.executemany(
                        """
                        INSERT INTO posture_logs
                        (timestamp, readable_time, local_date, posture_class, confidence, anomaly_score, is_bad, duration_sec)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('legacy_json_migrated', '1')"
                )
                conn.commit()

    def append_record(self, posture_class, confidence, anomaly_score, is_bad, duration_sec=5.0, timestamp=None):
        """Yeni bir duruş ölçüm kaydı ekler."""
        ts = float(timestamp if timestamp is not None else time.time())
        dt_local = datetime.fromtimestamp(ts)
        readable = dt_local.strftime("%Y-%m-%d %H:%M:%S")
        local_date = dt_local.strftime("%Y-%m-%d")
        dur = max(0.2, min(float(duration_sec), 30.0))

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO posture_logs
                    (timestamp, readable_time, local_date, posture_class, confidence, anomaly_score, is_bad, duration_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        readable,
                        local_date,
                        str(posture_class),
                        round(float(confidence), 3),
                        round(float(anomaly_score), 4),
                        1 if is_bad else 0,
                        round(dur, 2),
                    ),
                )
                conn.commit()

    def query_dataframe(self, since_ts=None, local_date=None):
        """Belirtilen filtreye göre duruş kayıtlarını DataFrame olarak döner."""
        query = (
            "SELECT timestamp, readable_time, local_date, posture_class AS class, "
            "confidence, anomaly_score, is_bad, duration_sec "
            "FROM posture_logs"
        )
        clauses = []
        params = []
        if since_ts is not None:
            clauses.append("timestamp >= ?")
            params.append(float(since_ts))
        if local_date is not None:
            clauses.append("local_date = ?")
            params.append(str(local_date))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp ASC"

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["is_bad"] = df["is_bad"].astype(bool)
            df["datetime"] = pd.to_datetime(df["readable_time"])
        return df

    def get_today_score(self):
        """Bugünkü aktif duruş kayıtlarından 0-100 ergonomi skorunu ve aktif dakikayı döner."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN posture_class != 'no_person' THEN duration_sec ELSE 0 END), 0.0) AS active_sec,
                    COALESCE(SUM(CASE WHEN posture_class = 'good_posture' THEN duration_sec ELSE 0 END), 0.0) AS good_sec,
                    COALESCE(AVG(CASE WHEN posture_class != 'no_person' THEN anomaly_score END), 0.0) AS avg_anom
                FROM posture_logs
                WHERE local_date = ?
                """,
                (today_str,),
            ).fetchone()

        if not row or row[0] <= 0:
            return None, 0.0
        active_sec, good_sec, avg_anom = row
        good_ratio = (good_sec / active_sec) * 100.0
        anomaly_penalty = min(25.0, float(avg_anom) * 5.0)
        score = int(max(0, min(100, round(good_ratio * 0.75 + (25.0 - anomaly_penalty)))))
        return score, active_sec / 60.0

    def get_daily_summary(self, days=7):
        """Son N günün özet tablosunu döner."""
        since_date = (datetime.now() - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    local_date,
                    SUM(CASE WHEN posture_class != 'no_person' THEN duration_sec ELSE 0 END) AS active_sec,
                    SUM(CASE WHEN posture_class = 'good_posture' THEN duration_sec ELSE 0 END) AS good_sec,
                    SUM(CASE WHEN posture_class = 'slouching' THEN duration_sec ELSE 0 END) AS slouch_sec,
                    SUM(CASE WHEN posture_class = 'leaning' THEN duration_sec ELSE 0 END) AS lean_sec,
                    AVG(CASE WHEN posture_class != 'no_person' THEN anomaly_score END) AS avg_anomaly
                FROM posture_logs
                WHERE local_date >= ?
                GROUP BY local_date
                ORDER BY local_date ASC
                """,
                conn,
                params=[since_date],
            )
        if not df.empty:
            df["active_min"] = (df["active_sec"] / 60.0).round(1)
            df["good_pct"] = ((df["good_sec"] / df["active_sec"].replace(0, 1)) * 100.0).round(1)
        return df

    def clear_all(self):
        """Tüm duruş kayıtlarını temizler."""
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM posture_logs")
                conn.commit()
        # Eski JSON dosyasını da senkronize temizle
        try:
            if os.path.exists(self.legacy_json_path):
                with open(self.legacy_json_path, "w", encoding="utf-8") as f:
                    json.dump([], f)
        except Exception:
            pass
