import soundfile as sf
from audio_processor import compress_audio

print("Bắt đầu nén âm thanh...")

# Chạy hàm nén với file mẫu, mức độ nén thử để ở mức 80 (khá cao)
y_goc, y_nen, sr = compress_audio("sample.wav", compression_level=80)

# Xuất kết quả ra một file âm thanh mới để nghe thử
output_file = "sample_compressed.wav"
sf.write(output_file, y_nen, sr)

print(f"Đã nén xong! File kết quả lưu tại: {output_file}")