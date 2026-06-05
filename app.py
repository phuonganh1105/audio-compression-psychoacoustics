import streamlit as st
import soundfile as sf
import matplotlib.pyplot as plt
import librosa.display
import numpy as np
import os
from audio_processor import compress_audio

# Thiết lập giao diện Web toàn màn hình
st.set_page_config(page_title="Audio Compression Project", layout="wide")
st.title("🎧 Visualizing Human Perception in Audio Compression")
st.markdown("---")

# Chia màn hình làm 2 cột theo tỷ lệ 1:2
col1, col2 = st.columns([1, 2])

# Cột 1: Bảng điều khiển và Chỉ số
with col1:
    st.header("1. Bảng điều khiển")
    uploaded_file = st.file_uploader("Tải file .wav lên đây", type=["wav"])
    
    # Thanh trượt tương tác (Interactive Control)
    compression_level = st.slider("Mức độ nén (Masking Threshold)", min_value=0, max_value=100, value=80, step=1)

    if uploaded_file is not None:
        st.write("**Bản gốc:**")
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("Chạy thuật toán Nén", use_container_width=True):
            with st.spinner('Đang phân tích phổ tần số và mô hình ATH...'):
                # Lưu file tạm để librosa có thể đọc
                temp_path = "temp_input.wav"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Gọi hàm nén từ file audio_processor.py (đã bao gồm các chỉ số Evaluation)
                y_goc, y_nen, sr, comp_ratio, snr = compress_audio(temp_path, compression_level)
                
                # Lưu file nén ra để Web phát lại
                output_path = "temp_output.wav"
                sf.write(output_path, y_nen, sr)
                
                # --- HIỂN THỊ CÁC CHỈ SỐ ĐÁNH GIÁ ---
                st.markdown("### Kết quả Phân tích")
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                # Tính toán dung lượng ước tính (đề phòng trường hợp nén vô cực)
                original_size_kb = os.path.getsize(temp_path) / 1024
                if comp_ratio == float('inf') or comp_ratio == 0:
                    compressed_size_kb = 0
                else:
                    compressed_size_kb = original_size_kb / comp_ratio
                
                # Hiển thị các ô chỉ số đẹp mắt
                metric_col1.metric(label="Tỷ lệ nén", value=f"{comp_ratio:.2f}:1" if comp_ratio != float('inf') else "∞:1")
                metric_col2.metric(label="Dung lượng nén", value=f"{compressed_size_kb:.0f} KB", delta=f"-{original_size_kb - compressed_size_kb:.0f} KB")
                metric_col3.metric(label="Chỉ số SNR", value=f"{snr:.2f} dB", help="Càng cao âm thanh càng ít méo.")
                
                st.success("Hoàn tất nén dữ liệu!")
                st.write("**Bản đã nén:**")
                st.audio(output_path, format='audio/wav')
                
                # --- LƯU TRỮ DỮ LIỆU ĐỂ VẼ BIỂU ĐỒ ---
                st.session_state['y_goc'] = y_goc
                st.session_state['y_nen'] = y_nen
                st.session_state['sr'] = sr

# Cột 2: Hiển thị Biểu đồ Trực quan hóa
with col2:
    st.header("2. Trực quan hóa (Spectrogram)")
    
    if 'y_goc' in st.session_state:
        # Tính toán STFT cho cả 2 bản để vẽ
        D_goc = librosa.amplitude_to_db(np.abs(librosa.stft(st.session_state['y_goc'])), ref=np.max)
        D_nen = librosa.amplitude_to_db(np.abs(librosa.stft(st.session_state['y_nen'])), ref=np.max)
        sr_val = st.session_state['sr']

        # Vẽ 2 biểu đồ xếp chồng lên nhau
        fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 8), sharex=True)
        
        # Biểu đồ 1: Bản gốc
        img1 = librosa.display.specshow(D_goc, y_axis='hz', x_axis='time', sr=sr_val, ax=ax[0], cmap='magma')
        ax[0].set_title('Bản gốc (Original Spectrogram)')
        
        # Biểu đồ 2: Bản đã nén
        img2 = librosa.display.specshow(D_nen, y_axis='hz', x_axis='time', sr=sr_val, ax=ax[1], cmap='magma')
        ax[1].set_title(f'Bản đã nén (Mức độ cắt: {compression_level}) - Các mảng màu đen là dữ liệu bị xóa')
        
        # Thêm thanh chú thích màu sắc (Colorbar)
        fig.colorbar(img1, ax=ax, format="%+2.0f dB")
        st.pyplot(fig)
    else:
        st.info("Hãy tải file lên và bấm 'Chạy thuật toán Nén' để xem sự thay đổi của dải tần số.")