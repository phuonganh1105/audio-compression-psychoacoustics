import librosa
import numpy as np

def calculate_snr(original, compressed):
    """Tính toán chỉ số SNR (Tín hiệu / Nhiễu)"""
    # Đảm bảo 2 mảng có cùng độ dài
    min_len = min(len(original), len(compressed))
    orig = original[:min_len]
    comp = compressed[:min_len]
    
    noise = orig - comp
    signal_power = np.sum(orig ** 2)
    noise_power = np.sum(noise ** 2)
    
    if noise_power == 0:
        return float('inf') # Không có nhiễu (giống nhau hoàn toàn)
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def compress_audio(file_path, compression_level):
    # 1. ĐỌC FILE & STFT
    y, sr = librosa.load(file_path, sr=None) 
    D = librosa.stft(y)
    magnitude = np.abs(D)  
    phase = np.angle(D)    

    mag_db = librosa.amplitude_to_db(magnitude, ref=np.max)

    # 2. TÍNH TOÁN NGƯỠNG ATH
    freqs = librosa.fft_frequencies(sr=sr)
    f = freqs + 1e-6 
    
    ath_db = 3.64 * (f/1000)**-0.8 - 6.5 * np.exp(-0.6 * (f/1000 - 3.3)**2) + 10**-3 * (f/1000)**4
    ath_matrix = np.tile(ath_db, (mag_db.shape[1], 1)).T

    # --- FIX LỖI THANG ĐO ---
    mag_db_spl = mag_db + 96 
    
    # 3. MASKING MODEL
    shift_up = (compression_level / 100.0) * 40 
    masking_threshold = ath_matrix + shift_up
    
    mask = mag_db_spl > masking_threshold
    
    compressed_magnitude = magnitude * mask

    # 4. KHÔI PHỤC ÂM THANH (iSTFT)
    D_modified = compressed_magnitude * np.exp(1.j * phase)
    y_compressed = librosa.istft(D_modified)

    # 5. TÍNH TOÁN CÁC CHỈ SỐ ĐÁNH GIÁ (EVALUATION METRICS)
    # Tỷ lệ nén dựa trên số lượng hệ số STFT bị xóa (chuyển thành 0)
    total_elements = mask.size
    retained_elements = np.sum(mask)
    compression_ratio = total_elements / retained_elements if retained_elements > 0 else float('inf')
    
    # SNR
    snr_value = calculate_snr(y, y_compressed)

    return y, y_compressed, sr, compression_ratio, snr_value