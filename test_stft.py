import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

file_path = "sample.wav"
print("Đang đọc file âm thanh...")
y, sr = librosa.load(file_path, sr=None)

print("Đang thực hiện STFT (Chuyển đổi miền Thời gian -> Tần số)...")
# 1. Tính toán STFT
# Đầu ra D là một ma trận chứa các số phức
D = librosa.stft(y)

# 2. Tính độ lớn (Magnitude) và chuyển sang thang đo decibel (dB) để tai người dễ cảm nhận
magnitude = np.abs(D)
mag_db = librosa.amplitude_to_db(magnitude, ref=np.max)

print(f"Kích thước ma trận tần số: {mag_db.shape}")
print("Đang vẽ biểu đồ Spectrogram...")

# 3. Vẽ biểu đồ
plt.figure(figsize=(10, 6))
librosa.display.specshow(mag_db, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram (Phổ tần số của âm thanh gốc)')
plt.tight_layout()

# Lưu biểu đồ thành file ảnh để sau này đưa vào Báo cáo (Report)
plt.savefig('spectrogram_original.png')
print("Đã lưu ảnh spectrogram_original.png vào thư mục dự án!")

# Hiển thị biểu đồ lên màn hình
plt.show()