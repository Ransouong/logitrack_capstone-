import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import altair as alt
import datetime

# --- STATE DICTIONARY ---
STATE_DICT = {
    'AC': 'Acre', 'AL': 'Alagoas', 'AP': 'Amapá', 'AM': 'Amazonas', 'BA': 'Bahia',
    'CE': 'Ceará', 'DF': 'Distrito Federal', 'ES': 'Espírito Santo', 'GO': 'Goiás',
    'MA': 'Maranhão', 'MT': 'Mato Grosso', 'MS': 'Mato Grosso do Sul', 'MG': 'Minas Gerais',
    'PA': 'Pará', 'PB': 'Paraíba', 'PR': 'Paraná', 'PE': 'Pernambuco', 'PI': 'Piauí',
    'RJ': 'Rio de Janeiro', 'RN': 'Rio Grande do Norte', 'RS': 'Rio Grande do Sul',
    'RO': 'Rondônia', 'RR': 'Roraima', 'SC': 'Santa Catarina', 'SP': 'São Paulo',
    'SE': 'Sergipe', 'TO': 'Tocantins'
}

def format_route(route_code):
    try:
        seller_state, customer_state = route_code.split('_')
        return f"{STATE_DICT.get(seller_state, seller_state)} ➡️ {STATE_DICT.get(customer_state, customer_state)}"
    except:
        return route_code

# Set page config
st.set_page_config(page_title="LogiTrack - Logistic Risk Prediction", page_icon="🚚", layout="wide")

@st.cache_resource
def load_assets():
    # Load pipeline
    pipeline = joblib.load('logitrack_production_pipeline.pkl')
    
    # Load vitals.json manifest
    with open('vitals.json', 'r') as f:
        vitals = json.load(f)
        
    # Load metrics.json
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
        
    return pipeline, vitals, metrics

st.title("🚚 LogiTrack: Enterprise Business Dashboard")
st.markdown("Sistem Prediksi Risiko Logistik - Kelompok 7 DSGA Capstone")

# --- USER GUIDE EXPANDER ---
with st.expander("📖 Panduan Penggunaan Aplikasi", expanded=True):
    st.markdown("""
    **Selamat Datang di LogiTrack!** Aplikasi ini membantu Anda memprediksi apakah sebuah paket akan mengalami keterlambatan pengiriman.
    
    **Cara Penggunaan:**
    1. **Isi Parameter di Sidebar:** Masukkan data pengiriman seperti Rute (Asal ➡️ Tujuan), Kategori Produk, Tanggal Transaksi, dan Dimensi Paket di sebelah kiri layar.
    2. **Perhatikan Musim:** Jika pesanan jatuh pada bulan **November atau Desember (Peak Season)**, model akan otomatis mengkalkulasi risiko keterlambatan ekstra akibat lonjakan volume akhir tahun.
    3. **Klik Analisis Risiko:** Sistem akan mengevaluasi probabilitas menggunakan model AI (*XGBoost* dengan *Threshold Tuning*).
    4. **Batasan Sistem:** Aplikasi ini dirancang khusus untuk kargo ritel. Jika berat paket melebih **30 Kg**, transaksi akan ditolak secara otomatis untuk mencegah halusinasi model.
    """)

# Load assets
try:
    pipeline, vitals, metrics = load_assets()
    optimal_threshold = metrics.get('optimal_threshold', 0.5)
except Exception as e:
    st.error(f"Gagal memuat aset model. Pastikan `train_model.py` sudah berhasil dijalankan. Error: {e}")
    st.stop()

# --- SIDEBAR INPUT ---
st.sidebar.header("⚙️ Parameter Pengiriman")

with st.sidebar.form("input_form"):
    rute_distribusi = st.selectbox(
        "Rute Distribusi (Asal ➡️ Tujuan)", 
        vitals["rute_distribusi"],
        format_func=format_route
    )
    product_category = st.selectbox("Kategori Produk", vitals["product_category_name_english"])
    
    # Menambahkan input tanggal untuk Peak Season
    order_date = st.date_input("Tanggal Transaksi", value=datetime.date(2026, 6, 18))
    
    product_weight_g = st.number_input("Berat Barang (Gram)", min_value=1.0, value=1000.0, step=100.0)
    
    st.markdown("**Dimensi Produk (cm)**")
    col1, col2, col3 = st.columns(3)
    with col1:
        length = st.number_input("Panjang", min_value=1.0, value=20.0)
    with col2:
        width = st.number_input("Lebar", min_value=1.0, value=20.0)
    with col3:
        height = st.number_input("Tinggi", min_value=1.0, value=20.0)
        
    volume_cm3 = length * width * height
    st.info(f"Volume terkalkulasi: {volume_cm3:,.2f} cm³")
    
    price = st.number_input("Harga Barang (BRL)", min_value=0.1, value=100.0, step=10.0)
    freight_value = st.number_input("Ongkos Kirim (BRL)", min_value=0.0, value=20.0, step=5.0)
    
    submit_button = st.form_submit_button(label="🔮 Analisis Risiko")

# --- DARK MODE HINT ---
st.sidebar.markdown("---")
st.sidebar.markdown("🌙 **Ingin Tampilan Gelap (Dark Mode)?**")
st.sidebar.caption("Klik menu tiga titik `⁝` di pojok kanan atas layar -> Pilih **Settings** -> Ubah opsi **Theme** ke Dark.")

# --- GUARDRAIL SYSTEM ---
if submit_button:
    if product_weight_g > 30000:
        st.error("🚫 Transaksi Ditolak: Paket melebihi kapasitas layanan kurir retail Olist (Maksimum 30 Kg). Silakan hubungi layanan kargo khusus korporat.")
        st.stop()

    # Pre-process inputs
    densitas_kargo = product_weight_g / (volume_cm3 + 1)
    ongkir_per_gram = freight_value / (product_weight_g + 1)
    
    # Peak Season Feature
    is_peak_season = 1 if order_date.month in [11, 12] else 0
    
    input_data = pd.DataFrame([{
        'rute_distribusi': rute_distribusi,
        'product_category_name_english': product_category,
        'product_weight_g': product_weight_g,
        'volume_cm3': volume_cm3,
        'densitas_kargo': densitas_kargo,
        'price': price,
        'freight_value': freight_value,
        'ongkir_per_gram': ongkir_per_gram,
        'is_peak_season': is_peak_season
    }])
    
    # Prediction with Optimal Threshold
    probabilities = pipeline.predict_proba(input_data)[0]
    prob_on_time = probabilities[0]
    prob_late = probabilities[1]
    
    # Menerapkan Custom Threshold
    prediction = 1 if prob_late >= optimal_threshold else 0
    
    # --- MAIN LAYOUT TABS ---
    tab1, tab2 = st.tabs(["🔮 Analisis Risiko & Dampak Bisnis", "📊 Transparansi Performa Model AI"])
    
    with tab1:
        st.subheader("Hasil Analisis Prediksi Risiko")
        st.info(f"💡 Info Sistem: Model saat ini mengambil keputusan 'Terlambat' jika probabilitas mencapai $\\ge$ {optimal_threshold*100:.1f}%. Probabilitas paket ini terlambat adalah **{prob_late*100:.1f}%**.")
        
        # Altair Bar Chart
        chart_data = pd.DataFrame({
            "Status": ["Tepat Waktu", "Terlambat"],
            "Probabilitas": [prob_on_time, prob_late]
        })
        
        bars = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X('Probabilitas:Q', axis=alt.Axis(format='%')),
            y=alt.Y('Status:N', sort=["Tepat Waktu", "Terlambat"]),
            color=alt.Color('Status:N', scale=alt.Scale(domain=["Tepat Waktu", "Terlambat"], range=["#28a745", "#dc3545"]), legend=None),
            tooltip=['Status', alt.Tooltip('Probabilitas:Q', format='.2%')]
        ).properties(height=150)
        
        text = bars.mark_text(
            align='left',
            baseline='middle',
            dx=3
        ).encode(
            text=alt.Text('Probabilitas:Q', format='.1%')
        )
        
        st.altair_chart(bars + text, use_container_width=True)
        
        # Business Impact Logic
        if prediction == 1:
            st.error("⚠️ **Peringatan Tinggi: Paket Berisiko Keterlambatan!**")
            st.markdown("### 📋 Rekomendasi Mitigasi Operasional:")
            st.markdown("- Alihkan ke layanan kurir prioritas/alternatif.")
            st.markdown("- Informasikan ke pelanggan mengenai potensi penundaan untuk meminimalisir rating buruk.")
            
            # Kalkulator Kerugian Bisnis Finansial
            estimasi_denda = 0.20 * price
            st.warning(f"💸 **Kalkulator Kerugian Bisnis Finansial:**\n\nEstimasi Denda Klaim Keterlambatan (20% x Harga Barang) = **BRL {estimasi_denda:,.2f}**")
        else:
            st.success("✅ **Status Aman: Paket Diprediksi Tepat Waktu.**")
            st.markdown("### 📋 Instruksi Pemrosesan SOP:")
            st.markdown("- Lanjutkan dengan standar operasional kurir normal (SOP).")
            st.markdown("- Pertahankan kecepatan proses fulfillment di gudang.")
            
    with tab2:
        st.subheader("Evaluasi & Transparansi Model (Optimized)")
        st.markdown(f"Data pengujian menggunakan algoritma **XGBoost** yang telah dioptimasi dengan *Threshold Tuning* (Batas Probabilitas Optimal = **{optimal_threshold:.2f}**).")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Metrik Kinerja")
            metric_df = pd.DataFrame({
                "Metrik": ["Precision", "Recall", "F1-Score"],
                "Kelas 0 (Tepat Waktu)": [metrics["precision_0"], metrics["recall_0"], metrics["f1_0"]],
                "Kelas 1 (Terlambat)": [metrics["precision_1"], metrics["recall_1"], metrics["f1_1"]]
            })
            st.dataframe(metric_df.style.format({
                "Kelas 0 (Tepat Waktu)": "{:.2%}",
                "Kelas 1 (Terlambat)": "{:.2%}"
            }), hide_index=True)
            
            st.metric("Macro F1-Score", f"{metrics.get('macro_f1', 0):.2%}")
            st.metric("Akurasi Total Model", f"{metrics['accuracy']:.2%}")
            
        with col2:
            st.markdown("#### Confusion Matrix")
            cm = metrics["confusion_matrix"]
            
            # Create a simple DataFrame for the heatmap
            cm_df = pd.DataFrame({
                "Prediksi Tepat Waktu": [cm[0][0], cm[1][0]],
                "Prediksi Terlambat": [cm[0][1], cm[1][1]]
            }, index=["Aktual Tepat Waktu", "Aktual Terlambat"])
            
            # Display using streamlit styled dataframe (Heatmap)
            st.dataframe(cm_df.style.background_gradient(cmap='Blues'))
            
else:
    st.info("👈 Silakan atur parameter pengiriman di bilah samping (sidebar) dan klik **'Analisis Risiko'**.")

# --- FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>© 2026 - LogiTrack Kelompok 7 DSGA Camp Batch 4 | Celerates Capstone Project</p>", unsafe_allow_html=True)
