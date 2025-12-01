import streamlit as st
import pandas as pd
from sklearn.naive_bayes import GaussianNB

# === KONFIGURASI HALAMAN ===
st.set_page_config(page_title="Prediksi Risiko Hipertensi", page_icon="", layout="centered")

# === GAYA TAMBAHAN ===
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 850px;
        margin: auto;
        background-color: #f9fafc;
        border-radius: 15px;
        box-shadow: 0 0 10px rgba(0,0,0,0.1);
    }
    h1, h2, h3 {
        text-align: center;
        color: #007BFF;
    }
    .stButton>button {
        background-color: #007BFF;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7em 1em;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #0056b3;
    }
</style>
""", unsafe_allow_html=True)

# === HEADER ===
st.markdown("<h1> Prediksi Risiko Hipertensi</h1>", unsafe_allow_html=True)
st.write("<p style='text-align:center; color:#444;'>Masukkan data pasien untuk menghitung kemungkinan risiko hipertensi.</p>", unsafe_allow_html=True)

# === LOAD DATASET ===
try:
    df = pd.read_csv("dataset_hipertensi.csv", sep=";")

    # tentukan kolom target
    if 'cardio' in df.columns:
        target_col = 'cardio'
    else:
        target_col = 'hypertension'

    # hapus kolom yang tidak dipakai
    for col in ['id', 'alco']:
        if col in df.columns:
            df = df.drop(columns=[col])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Latih model tanpa scaler (kamu bisa ubah nanti jika perlu)
    model = GaussianNB(priors=[0.5, 0.5])
    model.fit(X, y)

except Exception as e:
    st.error(f"⚠️ Gagal memuat dataset: {e}")
    st.stop()

# === FORM INPUT ===
st.subheader("🧍 Data Pasien")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Umur (tahun atau hari)", 1, 200000, 45)
    height = st.number_input("Tinggi Badan (cm)", 100, 220, 165)
    weight = st.number_input("Berat Badan (kg)", 30.0, 200.0, 65.0)
    gender = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"], horizontal=True)
    cholesterol = st.selectbox("Kolesterol", [1, 2, 3], 
                               format_func=lambda x: ["Normal", "Sedang(Batas Tinggi)", "Tinggi"][x-1])
with col2:
    gluc = st.selectbox("Glukosa", [1, 2, 3],
                        format_func=lambda x: ["Normal", "Pradiabetes", "Tinggi"][x-1])
    ap_hi = st.number_input("Tekanan Darah Sistolik (mmHg)", 50, 300, 120)
    ap_lo = st.number_input("Tekanan Darah Diastolik (mmHg)", 30, 200, 80)
    smoke = st.radio("Merokok?", ["Ya", "Tidak"], horizontal=True)
    active = st.radio("Aktivitas Fisik", ["Tidak Aktif", "Aktif"], horizontal=True)

# === PERSIAPKAN DATA INPUT ===
# Pastikan encoding sama dengan dataset (sesuaikan jika dataset berbeda)
gender_val = 2 if gender == "Laki-laki" else 1
smoke_val = 1 if smoke == "Tidak" else 0
active_val = 1 if active == "Aktif" else 0

# AUTO-DETECT AGE (hari/tahun)
if age > 200:  
    age_final = age      # dianggap hari
else:
    age_final = age * 365   # convert tahun → hari

new_data = pd.DataFrame([{
    "age": age_final,
    "gender": gender_val,
    "height": height,
    "weight": weight,
    "ap_hi": ap_hi,
    "ap_lo": ap_lo,
    "cholesterol": cholesterol,
    "gluc": gluc,
    "smoke": smoke_val,
    "active": active_val
}])

# pastikan urut sesuai dataset
new_data = new_data[X.columns]

# === PREDIKSI ===
if st.button("🔍 Hitung Risiko Hipertensi"):
    prob = model.predict_proba(new_data)[0][1] * 100

    st.markdown("---")
    st.markdown("<h3>📊 Hasil Prediksi Risiko</h3>", unsafe_allow_html=True)

    if prob < 30:
        st.success(f"🟢 Risiko Rendah ({prob:.2f}%) — Kondisi masih normal, pertahankan gaya hidup sehat.")
    elif prob < 60:
        st.warning(f"🟠 Risiko Sedang ({prob:.2f}%) — Perhatikan pola makan dan tekanan darah.")
    else:
        st.error(f"🔴 Risiko Tinggi ({prob:.2f}%) — Disarankan memeriksakan diri ke fasilitas kesehatan.")

    # === CATATAN MEDIS KHUSUS BERDASARKAN TEKANAN DARAH (konsisten pakai ap_hi/ap_lo) ===
    if ap_hi >= 180 or ap_lo >= 120:
        st.warning("⚠️ Hipertensi Derajat 3 / Hipertensi Berat — Segera periksa ke IGD atau tenaga medis.")
    elif ap_hi >= 160 or ap_lo >= 100:
        st.warning("⚠️ Tekanan darah termasuk Hipertensi Derajat 2 — Disarankan konsultasi dokter sesegera mungkin.")
    elif ap_hi >= 140 or ap_lo >= 90:
        st.info("ℹ️ Tekanan darah masuk Hipertensi Derajat 1 — Perlu pemantauan dan konsultasi medis.")

    # Jika model memprediksi rendah tapi tekanan darah sudah tinggi
    if prob < 30 and (ap_hi >= 140 or ap_lo >= 90):
        st.error(
            "**NOTE:** Tekanan darah Anda sudah tinggi walau model menghitung risiko rendah. "
            "Tetap periksakan ke tenaga kesehatan dan pantau tekanan darah secara berkala."
        )

    st.markdown("#### 📋 Data Pasien yang Dimasukkan")
    st.dataframe(new_data)

# === CSS UNTUK TABEL REFERENSI (tetap di bawah) ===
table_style = """
<style>
th, td {
    padding: 8px 12px;
    text-align: center;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 30px;
}
th {
    background-color: #007BFF;
    color: white;
}
tr:nth-child(even) {
    background-color: #f2f2f2;
}
tr:hover {
    background-color: #e6f0ff;
}
</style>
"""
st.markdown(table_style, unsafe_allow_html=True)

# (tabel referensi kamu bisa ditambahkan di bawah seperti sebelumnya)

# === CSS UNTUK TABEL ===
table_style = """
<style>
th, td {
    padding: 8px 12px;
    text-align: center;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 30px;
}
th {
    background-color: #007BFF;
    color: white;
}
tr:nth-child(even) {
    background-color: #f2f2f2;
}
tr:hover {
    background-color: #e6f0ff;
}
</style>
"""
st.markdown(table_style, unsafe_allow_html=True)

# === TABEL REFERENSI ===
st.markdown("#### Tekanan Darah (Sistolik / Diastolik)")
st.markdown("""
Systolic Blood Pressure (SBP) adalah tekanan tertinggi dalam pembuluh darah saat jantung berkontraksi, sedangkan Diastolic Blood Pressure (DBP) adalah tekanan terendah saat jantung beristirahat di antara detakan. Keduanya, apabila berada pada nilai tinggi secara konsisten, meningkatkan risiko hipertensi dan berbagai komplikasi kardiovaskular.
""")
st.markdown("""
<table border='1'>
<tr><th>Kategori</th><th>Sistolik (mmHg)</th><th>Diastolik (mmHg)</th></tr>

<tr>
<td>Normal</td>
<td><120</td>
<td><80</td>
</tr>

<tr>
<td>Prehipertensi</td>
<td>120–139</td>
<td>80–89</td>
</tr>

<tr>
<td>Hipertensi Tahap 1</td>
<td>140–159</td>
<td>90–99</td>
</tr>

<tr>
<td>Hipertensi Tahap 2</td>
<td>≥160</td>
<td>≥100</td>
</tr>

<tr>
<td colspan='3' style='text-align:left; padding:6px; font-size:13px;'>
<i>Source: JNC 7 – The Seventh Report of the Joint National Committee on High Blood Pressure (2003)</i>
</td>
</tr>
</table>
""", unsafe_allow_html=True)

st.markdown("#### Kolesterol Total")
st.markdown("Peningkatan kadar LDL menyebabkan akumulasi lipid dan pembentukan plak pada dinding arteri. Penyempitan dan kekakuan arteri ini dapat meningkatkan tekanan darah dan risiko hipertensi.")
st.markdown("""
<table border='1'>
<tr><th>Kategori</th><th>Kadar (mg/dL)</th></tr>
<tr><td>Normal</td><td><200</td></tr>
<tr><td>Batas Tinggi</td><td>200–239</td></tr>
<tr><td>Tinggi</td><td>≥240</td></tr>
<tr>
<td colspan='2' style='text-align:left; padding:6px; font-size:13px;'>
<i>Source: NCEP ATP III – National Cholesterol Education Program, NIH/NHLBI</i>
</td>
</tr>
</table>
""", unsafe_allow_html=True)

st.markdown("#### Glukosa Darah")
st.markdown("""
Hiperglikemia berkepanjangan memicu resistensi insulin dan kerusakan pembuluh darah, sehingga berkontribusi pada peningkatan tekanan darah..
""")
st.markdown("""
<table border='1'>
<tr><th>Kategori</th><th>Kadar (mg/dL)</th></tr>
<tr><td>Normal</td><td><100</td></tr>
<tr><td>Pra-Diabetes</td><td>100–125</td></tr>
<tr><td>Tinggi</td><td>≥126</td></tr>
<tr>
<td colspan='2' style='text-align:left; padding:6px; font-size:13px;'>
<i>Source: American Diabetes Association (ADA) – Standards of Medical Care in Diabetes</i>
</td>
</tr>
</table>
""", unsafe_allow_html=True)

st.markdown("#### Aktivitas Fisik")
st.markdown("""
Aktivitas fisik teratur dapat membantu menurunkan tekanan darah dengan meningkatkan elastisitas pembuluh darah, memperbaiki fungsi jantung, dan menurunkan resistensi insulin.
""")

st.markdown("""
<table border='1'>
<tr><th>Kategori</th><th>Intensitas & Durasi</th></tr>

<tr>
<td>Tidak Aktif</td>
<td><150 menit/minggu aktivitas intensitas sedang</td>
</tr>

<tr>
<td>Memenuhi Rekomendasi</td>
<td>≥150 menit/minggu aktivitas sedang (moderate)<br>
atau ≥75 menit/minggu aktivitas tinggi (vigorous)</td>
</tr>

<tr>
<td colspan='2' style='text-align:left; padding:6px; font-size:13px;'>
<b>Apa itu aktivitas intensitas sedang (moderate)?</b><br>
Aktivitas intensitas sedang adalah aktivitas yang meningkatkan detak jantung dan pernapasan, tetapi masih memungkinkan untuk berbicara. Contohnya:<br>
• Jalan cepat (brisk walking)<br>
• Bersepeda santai (10–12 mph)<br>
• Menari<br>
• Berkebun ringan<br>
• Senam ringan<br><br>

<b>Aktivitas intensitas tinggi (vigorous)</b> termasuk:<br>
• Lari<br>
• Bersepeda cepat<br>
• Olahraga kompetitif (futsal, basket)<br>
• Berenang intensif<br><br>

<i>Source: WHO & American Heart Association (AHA) – Physical Activity Guidelines</i>
</td>
</tr>
</table>
""", unsafe_allow_html=True)

st.markdown("<hr><p style='text-align:center; color:gray;'>© 2025 Prediksi Risiko Hipertensi</p>", unsafe_allow_html=True)
