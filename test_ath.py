import numpy as np
import matplotlib.pyplot as plt

print("Đang tính toán đường cong ATH...")

# Tạo một mảng các tần số từ 20 Hz đến 20000 Hz (giới hạn nghe của người)
f = np.linspace(20, 20000, 1000)

# Chuyển đổi sang kHz để áp dụng đúng công thức Terhardt
f_k = f / 1000.0 

# Công thức tính ngưỡng nghe tuyệt đối (ATH)
ath = 3.64 * (f_k ** -0.8) - 6.5 * np.exp(-0.6 * (f_k - 3.3) ** 2) + (10 ** -3) * (f_k ** 4)

print("Đang vẽ biểu đồ ATH...")

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))
plt.plot(f, ath, color='red', linewidth=2, label='Đường cong ATH')

# Thường dùng thang đo Logarit cho trục tần số để dễ nhìn các dải âm trầm
plt.xscale('log') 
plt.xlabel('Tần số (Hz) - Thang đo Log')
plt.ylabel('Ngưỡng nghe (dB SPL)')
plt.title('Absolute Threshold of Hearing (ATH) - Giới hạn nghe của tai người')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.axhline(0, color='black', linewidth=0.5)
plt.legend()

# Lưu biểu đồ vào máy
plt.savefig('ath_curve.png')
print("Đã lưu ảnh ath_curve.png vào thư mục dự án!")

# Hiển thị lên màn hình
plt.show()