import librosa
file_path = "sample.wav" 
print(f"Đang phân tích file: {file_path}...\n")
y, sr = librosa.load(file_path, sr=None)
duration = librosa.get_duration(y=y, sr=sr)
print("-" * 30)
print("🎧 KẾT QUẢ TRÍCH XUẤT THÔNG SỐ 🎧")
print("-" * 30)
print(f"1. Tần số lấy mẫu (Sample Rate): {sr} Hz")
print(f"2. Thời lượng (Duration)       : {duration:.2f} giây")
print(f"3. Tổng số điểm dữ liệu        : {len(y)} samples")
print(f"4. Giá trị biên độ lớn nhất    : {max(y):.4f}")
print(f"5. Giá trị biên độ nhỏ nhất    : {min(y):.4f}")
print("-" * 30)