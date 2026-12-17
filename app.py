import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Konfigurasi halaman
st.set_page_config(
    page_title="TomatoCare | Klasifikasi Daun Tomat",
    page_icon="🍅",
    layout="wide"
)

# CSS tampilan
st.markdown("""
<style>
.stApp {
    background-color: #f5f8f4;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}
.hero {
    background: linear-gradient(120deg, #174d35, #31845a);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}
.hero p {
    color: #e4f2e8;
    font-size: 16px;
}
.panel {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #e4ebe4;
    margin-bottom: 18px;
}
.result {
    background: #e8f5ec;
    border-left: 6px solid #2e8b57;
    padding: 22px;
    border-radius: 14px;
    margin-top: 15px;
}
.small-muted {
    color: #6b7c70;
    font-size: 14px;
}
div[data-testid="stProgressBar"] > div > div {
    background-color: #319363;
}

/* Perbaikan kontras tulisan */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stMarkdown,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stFileUploader"] {
    color: #263b2d !important;
}

[data-testid="stFileUploader"] section {
    background-color: #ffffff !important;
    border: 1px dashed #319363 !important;
}


/* Judul utama tetap putih */
.hero,
.hero h1,
.hero p {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)

# Daftar kelas
nama_kelas = [
    "Bercak_Kering_Awal",
    "Busuk_Daun",
    "Daun_Sehat",
    "Virus_Keriting_Kuning"
]

deskripsi = {
    "Bercak_Kering_Awal": "Daun terindikasi mengalami penyakit bercak kering awal.",
    "Busuk_Daun": "Daun terindikasi mengalami penyakit busuk daun.",
    "Daun_Sehat": "Daun teridentifikasi sebagai daun sehat.",
    "Virus_Keriting_Kuning": "Daun terindikasi mengalami gejala virus keriting kuning."
}

lokasi_model = "model_lanjutan_terbaik.keras"

lokasi_model = (
    "/content/drive/MyDrive/HASIL_MOBILENETV2/"
    "model_lanjutan_terbaik.keras"
)

@st.cache_resource
def muat_model():
    return tf.keras.models.load_model(lokasi_model)

# Header
st.markdown("""
<div class="hero">
    <h1>🍅 TomatoCare</h1>
    <p>Sistem Klasifikasi Penyakit Daun Tomat Berbasis Citra
    Menggunakan Metode MobileNetV2</p>
</div>
""", unsafe_allow_html=True)

# Informasi
st.markdown("""
<div class="panel">
    <h3 style="color:#245c3c;">🌱 Tentang Aplikasi</h3>
    <p style="color:#52665a;">
    Aplikasi ini menggunakan model deep learning MobileNetV2
    untuk mengklasifikasikan citra daun tomat ke dalam empat
    kategori, yaitu Bercak Kering Awal, Busuk Daun, Daun Sehat,
    dan Virus Keriting Kuning.
    </p>
</div>
""", unsafe_allow_html=True)

# Memuat model
try:
    model = muat_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Area utama
kolom_upload, kolom_info = st.columns([1.15, 0.85])

with kolom_upload:
    st.markdown("### 📤 Unggah Gambar Daun")
    file_gambar = st.file_uploader(
        "Pilih gambar daun tomat",
        type=["jpg", "jpeg", "png"],
        help="Gunakan gambar daun tomat yang jelas."
    )

    if file_gambar is not None:
        gambar_asli = Image.open(file_gambar).convert("RGB")
        st.image(
            gambar_asli,
            caption="Gambar daun tomat yang diunggah",
            use_container_width=True
        )

with kolom_info:
    st.markdown("### 🔍 Petunjuk Penggunaan")
    st.markdown("""
    <div class="panel">
        <p>1. Siapkan gambar daun tomat.</p>
        <p>2. Klik tombol Browse files.</p>
        <p>3. Pilih gambar dari perangkat.</p>
        <p>4. Tunggu proses klasifikasi.</p>
        <p>5. Lihat hasil prediksi di bawah.</p>
    </div>
    """, unsafe_allow_html=True)

# Prediksi
if file_gambar is not None:
    if st.button("🔬 Klasifikasikan Gambar", type="primary", use_container_width=True):
        with st.spinner("Sedang menganalisis gambar..."):
            gambar = gambar_asli.resize((224, 224))
            gambar_array = np.array(gambar, dtype=np.float32)
            gambar_array = np.expand_dims(gambar_array, axis=0)

            gambar_array = tf.keras.applications.mobilenet_v2.preprocess_input(
                gambar_array
            )

            prediksi = model.predict(gambar_array, verbose=0)[0]
            indeks = int(np.argmax(prediksi))
            kelas_terpilih = nama_kelas[indeks]
            confidence = float(prediksi[indeks]) * 100

        st.markdown("---")
        st.markdown("## 📊 Hasil Klasifikasi")

        st.markdown(f"""
        <div class="result">
            <p class="small-muted">HASIL PREDIKSI MODEL</p>
            <h2 style="color:#245c3c;">
                {kelas_terpilih.replace('_', ' ')}
            </h2>
            <h3 style="color:#2e8b57;">
                Tingkat keyakinan: {confidence:.2f}%
            </h3>
            <p style="color:#52665a;">
                {deskripsi[kelas_terpilih]}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📈 Distribusi Probabilitas Setiap Kelas")

        for i, kelas in enumerate(nama_kelas):
            nilai = float(prediksi[i])
            st.markdown(f"**{kelas.replace('_', ' ')} — {nilai * 100:.2f}%**")
            st.progress(nilai)

        st.caption(
            "Catatan: Persentase merupakan probabilitas keluaran model, "
            "bukan kepastian diagnosis. Hasil dipengaruhi kualitas dan "
            "kondisi gambar."
        )

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#718078;'>"
    "TomatoCare · MobileNetV2 · Klasifikasi Penyakit Daun Tomat"
    "</p>",
    unsafe_allow_html=True
)
