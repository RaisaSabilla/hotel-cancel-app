"""Aplikasi Prediksi Pembatalan Booking Hotel.

Tugas Besar Machine Learning - Part 3
Model: Random Forest (hasil tuning di Part 2) yang disimpan sebagai pipeline scikit-learn,
sudah termasuk preprocessing (StandardScaler + OneHotEncoder).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_FILES = ["model_hotel_cancel.pth", "model_hotel_cancel.pkl"]  # .pth utama, .pkl cadangan
SAMPLE_CSV = BASE_DIR / "data_contoh" / "contoh_booking.csv"

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

COUNTRY_NAMES = {
    "PRT": "Portugal", "GBR": "Inggris", "FRA": "Prancis", "ESP": "Spanyol",
    "DEU": "Jerman", "ITA": "Italia", "IRL": "Irlandia", "BEL": "Belgia",
    "BRA": "Brasil", "USA": "Amerika Serikat", "NLD": "Belanda", "CHE": "Swiss",
    "AUT": "Austria", "CHN": "Tiongkok", "SWE": "Swedia", "POL": "Polandia",
    "NOR": "Norwegia", "DNK": "Denmark", "RUS": "Rusia", "ROU": "Rumania",
    "FIN": "Finlandia", "CHL": "Chili", "ISR": "Israel", "IND": "India",
    "JPN": "Jepang", "AUS": "Australia", "CAN": "Kanada", "ARG": "Argentina",
    "LUX": "Luksemburg", "TUR": "Turki", "IDN": "Indonesia", "Unknown": "Tidak diketahui",
}

# Nilai awal form (dipakai juga untuk tombol contoh)
DEFAULTS = {
    "hotel": "City Hotel",
    "arrival": dt.date(2017, 8, 15),
    "lead_time": 10,
    "weekend": 1,
    "week": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market": "Online TA",
    "channel": "TA/TO",
    "deposit": "No Deposit",
    "customer": "Transient",
    "adr": 100.0,
    "parking": 0,
    "special": 1,
    "prev_canc": 0,
    "prev_ok": 0,
    "repeated": False,
    "changes": 0,
    "waiting": 0,
    "reserved": "A",
    "assigned": "A",
    "agent": "9",
}

EXAMPLES = {
    "risky": {
        "hotel": "City Hotel", "arrival": dt.date(2017, 8, 15), "lead_time": 250,
        "weekend": 2, "week": 3, "adults": 2, "market": "Online TA", "channel": "TA/TO",
        "deposit": "No Deposit", "customer": "Transient", "adr": 60.0,
        "parking": 0, "special": 0, "country": "PRT", "agent": "9", "changes": 0,
        "prev_canc": 1,
    },
    "safe": {
        "hotel": "Resort Hotel", "arrival": dt.date(2017, 5, 10), "lead_time": 6,
        "weekend": 0, "week": 2, "adults": 2, "market": "Direct", "channel": "Direct",
        "deposit": "No Deposit", "customer": "Transient", "adr": 70.0,
        "parking": 1, "special": 2, "country": "GBR", "agent": "0", "changes": 1,
    },
}

st.set_page_config(page_title="Prediksi Pembatalan Hotel", page_icon="🏨", layout="wide")


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    for name in MODEL_FILES:
        path = BASE_DIR / name
        if path.exists():
            return joblib.load(path), name
    raise FileNotFoundError(
        "File model tidak ditemukan. Letakkan model_hotel_cancel.pth di folder yang sama dengan app.py."
    )


def get_options(model) -> dict[str, list[str]]:
    """Ambil daftar kategori langsung dari model agar form selalu cocok dengan data latih."""
    prep = model.named_steps["prep"]
    cols = dict((name, c) for name, _, c in prep.transformers_)["cat"]
    cats = prep.named_transformers_["cat"].categories_
    return {c: [str(v) for v in values] for c, values in zip(cols, cats)}


def prepare(df: pd.DataFrame, model) -> tuple[pd.DataFrame | None, list[str]]:
    """Terapkan aturan pembersihan yang sama seperti di notebook Part 2."""
    d = df.copy()
    if "children" in d:
        d["children"] = d["children"].fillna(0)
    if "agent" in d:
        d["agent"] = d["agent"].fillna(0).astype(float).astype(int).astype(str)
    if "country" in d:
        d["country"] = d["country"].fillna("Unknown")
    if "total_nights" not in d and {"stays_in_weekend_nights", "stays_in_week_nights"} <= set(d.columns):
        d["total_nights"] = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]

    needed = list(model.named_steps["prep"].feature_names_in_)
    missing = [c for c in needed if c not in d.columns]
    if missing:
        return None, missing
    return d[needed], []


def risk_level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "Berisiko batal"
    if p >= 0.6 * threshold:
        return "Waspada"
    return "Aman"


# ----------------------------------------------------------------------------
# Form state
# ----------------------------------------------------------------------------
def init_state():
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def load_example(name: str):
    for key, value in {**DEFAULTS, **EXAMPLES[name]}.items():
        st.session_state[key] = value


def country_label(code: str) -> str:
    return f"{code} - {COUNTRY_NAMES[code]}" if code in COUNTRY_NAMES else code


def agent_label(code: str) -> str:
    return "0 - Tanpa agen" if code == "0" else f"Agen {code}"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
model, model_file = load_model()
options = get_options(model)
init_state()

with st.sidebar:
    st.header("Pengaturan")
    threshold = st.slider(
        "Ambang batas prediksi batal",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Booking dengan probabilitas batal di atas ambang ini ditandai 'Berisiko batal'. "
             "Menurunkan ambang membuat lebih banyak pembatalan terdeteksi (recall naik), "
             "tetapi lebih banyak peringatan palsu (precision turun).",
    )
    st.divider()
    st.subheader("Tentang model")
    st.caption(f"Random Forest hasil tuning (file: `{model_file}`)")
    st.markdown(
        "Performa pada data uji (Part 2):\n\n"
        "- ROC-AUC **0,912**\n"
        "- Accuracy **0,847**\n"
        "- Precision **0,756**\n"
        "- Recall **0,651**\n"
        "- F1 **0,699**"
    )
    st.divider()
    st.caption("Tugas Besar Machine Learning - Part 3\n\nRaisha Sabilla Junaedi Narios (202343501440)")

st.title("🏨 Prediksi Pembatalan Booking Hotel")
st.write(
    "Masukkan data booking untuk memperkirakan apakah tamu akan membatalkan reservasi. "
    "Model dilatih dari dataset *Hotel Booking Demand* (booking tahun 2015-2017)."
)

tab_single, tab_batch, tab_about = st.tabs(["Prediksi satu booking", "Prediksi banyak booking (CSV)", "Tentang aplikasi"])

# --------------------------- Tab 1: prediksi tunggal ---------------------------
with tab_single:
    c1, c2, c3 = st.columns([1, 1, 4])
    c1.button("Contoh: berisiko", on_click=load_example, args=("risky",), use_container_width=True)
    c2.button("Contoh: aman", on_click=load_example, args=("safe",), use_container_width=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Data booking")
        a, b = st.columns(2)
        a.selectbox("Jenis hotel", options["hotel"], key="hotel")
        b.date_input(
            "Tanggal kedatangan", key="arrival",
            min_value=dt.date(2015, 1, 1), max_value=dt.date(2030, 12, 31),
        )
        a, b, c = st.columns(3)
        a.number_input("Lead time (hari)", min_value=0, max_value=800, key="lead_time",
                       help="Selang hari antara tanggal pemesanan dan tanggal kedatangan.")
        b.number_input("Malam akhir pekan", min_value=0, max_value=20, key="weekend")
        c.number_input("Malam hari kerja", min_value=0, max_value=50, key="week")

        a, b, c = st.columns(3)
        a.number_input("Dewasa", min_value=0, max_value=10, key="adults")
        b.number_input("Anak", min_value=0, max_value=10, key="children")
        c.number_input("Bayi", min_value=0, max_value=10, key="babies")

        a, b = st.columns(2)
        a.selectbox("Segmen pasar", options["market_segment"], key="market")
        b.selectbox("Saluran distribusi", options["distribution_channel"], key="channel")
        a.selectbox("Jenis deposit", options["deposit_type"], key="deposit")
        b.selectbox("Jenis pelanggan", options["customer_type"], key="customer")

        a, b, c = st.columns(3)
        a.number_input("Tarif per malam (ADR)", min_value=0.0, max_value=6000.0, step=5.0, key="adr",
                       help="Average Daily Rate: rata-rata tarif per malam.")
        b.number_input("Permintaan khusus", min_value=0, max_value=5, key="special")
        c.number_input("Tempat parkir diminta", min_value=0, max_value=8, key="parking")

        with st.expander("Data tambahan (opsional)"):
            a, b, c = st.columns(3)
            a.selectbox("Paket makan", options["meal"], key="meal")
            b.selectbox("Negara asal", options["country"], key="country", format_func=country_label)
            c.selectbox("Agen", sorted(options["agent"], key=int), key="agent", format_func=agent_label)
            a, b, c = st.columns(3)
            a.selectbox("Tipe kamar dipesan", options["reserved_room_type"], key="reserved")
            b.selectbox("Tipe kamar diberikan", options["assigned_room_type"], key="assigned")
            c.checkbox("Tamu berulang", key="repeated")
            a, b, c = st.columns(3)
            a.number_input("Pembatalan sebelumnya", min_value=0, max_value=30, key="prev_canc")
            b.number_input("Booking sebelumnya tidak batal", min_value=0, max_value=80, key="prev_ok")
            c.number_input("Perubahan booking", min_value=0, max_value=25, key="changes")
            a.number_input("Hari di daftar tunggu", min_value=0, max_value=400, key="waiting")

    ss = st.session_state
    arrival: dt.date = ss["arrival"]
    row = {
        "hotel": ss["hotel"],
        "lead_time": ss["lead_time"],
        "arrival_date_year": arrival.year,
        "arrival_date_month": MONTHS[arrival.month - 1],
        "arrival_date_week_number": int(arrival.isocalendar().week),
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": ss["weekend"],
        "stays_in_week_nights": ss["week"],
        "adults": ss["adults"],
        "children": ss["children"],
        "babies": ss["babies"],
        "meal": ss["meal"],
        "country": ss["country"],
        "market_segment": ss["market"],
        "distribution_channel": ss["channel"],
        "is_repeated_guest": int(ss["repeated"]),
        "previous_cancellations": ss["prev_canc"],
        "previous_bookings_not_canceled": ss["prev_ok"],
        "reserved_room_type": ss["reserved"],
        "assigned_room_type": ss["assigned"],
        "booking_changes": ss["changes"],
        "deposit_type": ss["deposit"],
        "agent": ss["agent"],
        "days_in_waiting_list": ss["waiting"],
        "customer_type": ss["customer"],
        "adr": ss["adr"],
        "required_car_parking_spaces": ss["parking"],
        "total_of_special_requests": ss["special"],
    }

    with right:
        st.subheader("Hasil prediksi")
        total_guests = ss["adults"] + ss["children"] + ss["babies"]
        if total_guests < 1:
            st.error("Jumlah tamu (dewasa + anak + bayi) minimal 1.")
        else:
            X, _ = prepare(pd.DataFrame([row]), model)
            proba = float(model.predict_proba(X)[0, 1])
            level = risk_level(proba, threshold)

            m1, m2 = st.columns(2)
            m1.metric("Probabilitas batal", f"{proba:.1%}")
            m2.metric("Prediksi", level.replace(" batal", ""))
            st.progress(min(max(proba, 0.0), 1.0))
            st.caption(f"Ambang batas saat ini: {threshold:.0%}")

            if level == "Berisiko batal":
                st.error("**Berisiko batal.** Saran tindakan:")
                st.markdown(
                    "- Kirim konfirmasi ulang ke tamu sebelum kedatangan.\n"
                    "- Pertimbangkan meminta deposit"
                    + (" (saat ini **No Deposit**).\n" if ss["deposit"] == "No Deposit" else ".\n")
                    + "- Pertimbangkan overbooking terukur untuk tanggal ini."
                )
            elif level == "Waspada":
                st.warning("**Waspada.** Saran tindakan:")
                st.markdown(
                    "- Kirim pengingat atau minta konfirmasi mendekati tanggal kedatangan.\n"
                    "- Pantau booking ini bersama booking lain di tanggal yang sama."
                )
            else:
                st.success("**Aman.** Booking kemungkinan besar tetap berjalan. Tidak perlu tindakan khusus.")

            st.caption(
                f"Total malam menginap: {ss['weekend'] + ss['week']} | "
                f"Tamu: {total_guests} | Minggu kedatangan: {row['arrival_date_week_number']}"
            )

# --------------------------- Tab 2: prediksi massal ---------------------------
with tab_batch:
    st.subheader("Daftar booking berisiko")
    st.write(
        "Unggah file CSV berisi banyak booking dengan format kolom yang sama seperti dataset "
        "*Hotel Booking Demand*. Hasilnya diurutkan dari probabilitas batal tertinggi."
    )
    if SAMPLE_CSV.exists():
        st.download_button(
            "Unduh contoh CSV", SAMPLE_CSV.read_bytes(), file_name="contoh_booking.csv", mime="text/csv"
        )
    uploaded = st.file_uploader("Unggah file CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:  # noqa: BLE001
            st.error(f"File tidak dapat dibaca: {exc}")
            raw = None
        if raw is not None:
            Xb, missing = prepare(raw, model)
            if missing:
                st.error("Kolom berikut tidak ditemukan di CSV: " + ", ".join(missing))
            else:
                probs = model.predict_proba(Xb)[:, 1]
                out = raw.copy()
                out.insert(0, "probabilitas_batal", probs.round(4))
                out.insert(1, "status", [risk_level(p, threshold) for p in probs])
                out = out.sort_values("probabilitas_batal", ascending=False).reset_index(drop=True)

                k1, k2, k3 = st.columns(3)
                k1.metric("Jumlah booking", f"{len(out):,}")
                k2.metric("Berisiko batal", f"{(out['status'] == 'Berisiko batal').sum():,}")
                k3.metric("Rata-rata probabilitas", f"{probs.mean():.1%}")

                show = ["probabilitas_batal", "status"] + [c for c in raw.columns][:8]
                st.dataframe(
                    out[show],
                    use_container_width=True,
                    column_config={
                        "probabilitas_batal": st.column_config.ProgressColumn(
                            "probabilitas_batal", min_value=0.0, max_value=1.0, format="%.2f"
                        )
                    },
                )
                st.download_button(
                    "Unduh hasil lengkap (CSV)",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi.csv",
                    mime="text/csv",
                )

# --------------------------- Tab 3: tentang ---------------------------
with tab_about:
    st.subheader("Cara kerja")
    st.markdown(
        "1. Staf reservasi mengisi data booking pada form.\n"
        "2. Aplikasi menyusun 29 fitur yang sama seperti saat model dilatih, termasuk bulan, minggu, dan "
        "total malam yang dihitung otomatis dari tanggal kedatangan dan lama menginap.\n"
        "3. Pipeline model (StandardScaler + OneHotEncoder + Random Forest) menghitung probabilitas batal.\n"
        "4. Hasil ditampilkan sebagai **Aman**, **Waspada**, atau **Berisiko batal** beserta saran tindakan."
    )
    st.subheader("Catatan penting")
    st.markdown(
        "- Model dilatih dari data booking 2015-2017 dua hotel di Portugal. Prediksi untuk hotel atau "
        "periode lain hanya sebagai gambaran.\n"
        "- Hasil adalah probabilitas, bukan kepastian. Recall kelas batal pada data uji sekitar 65%, "
        "artinya sebagian pembatalan tidak terdeteksi.\n"
        "- Faktor yang paling berpengaruh menurut Random Forest: lead time, negara asal (Portugal), "
        "jumlah permintaan khusus, ADR, dan permintaan tempat parkir."
    )
