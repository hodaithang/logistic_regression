import numpy as np
import matplotlib.pyplot as plt

epochs = 2000
lr = 0.1

#
def sigmoid(z):
    return 1/(1 + np.exp(-z))

X = np.array([[1], [2], [3.5], [5], [6.5]])
Y = np.array([[0], [0], [0], [1], [1]])
n = len(X)

#
W = np.random.randn(1,1)   # tạo mảng 1x1 với giá trị random
b = np.random.randn(1,1)   # PS: khi khởi tạo giá trị ban đầu khác nhau thì kết quả trọng số tối ưu sẽ tiến về 1 giá trị nhưng sẽ có lệch nhẹ

#
for i in range(epochs):  # epochs = 2000 nghĩa là chạy từ 0,1,2,...1999 
    Z = X @ W + b       # Z là ma trận 5x1
    Y_hat = 1/(1 + np.exp(-Z))   # Y_hat là ma trận 5x1 - không đổi vì là hàm của Z
    error = Y_hat - Y   # error là ma trận 5x1

    #
    db = np.sum(error)/ n   # kết quả là 1 số 
    dW = X.T @ error / n    # kết quả là 1 số

    b = b - lr*db
    W = W - lr*dW
    
    if ((i+1) % 400 ==0) :      # nếu để i % 400 thì có 2 vấn đề: first là in ra ở vòng lặp thứ 0 --> sai, second là không chạy đến đủ 2000 mà chỉ đến 1999
        loss = - (Y.T @ np.log(Y_hat) + (1-Y).T @ np.log(1-Y_hat)) / n  # kết quả là 1 số 
        print(f"Giá trị Loss sau ở vòng lặp thứ {i+1} là: {loss.item():.4f}")

#
print(f"Sau {epochs} lần điều chỉnh trọng số thì kết quả là: b = {b.item():.4f} và w = {W.item():.4f}")
xi = float(input("Nhập số giờ học để dự đoán đậu hay rớt: "))
z_pred = b + W*xi
y_pred = 1/(1 + np.exp(-z_pred))
if (y_pred >= 0.5):
    print(f"Bạn này có khả năng PASS là: {(y_pred*100).item():.4f}%")
else: 
    print(f"Bạn này có khả năng FAIL là: {(100-y_pred*100).item():.4f}%")

# Dự đoán để vẽ cho 2 sinh viên mới --> mục đích là chấm 2 điểm mới
x_new = np.array([[xi],[5.5]])     # là ma trận 2x1
y_new = sigmoid(x_new @ W + b)      # kết quả là ma trận 2x1 không đổi so với x_new


# VẼ PLOT

# Tạo khung (nếu muốn vẽ nhiều plot trong 1 khung)
plt.figure(figsize=(8, 5))

# Lớp 1: Chấm 5 điểm dữ liệu thực tế (3 điểm 0 ở đáy, 2 điểm 1 ở đỉnh)
plt.scatter(X, Y, color='blue', s=80, zorder=4, label='Dữ liệu thực tế (5 SV)')

# Lớp 2: Rải 200 điểm từ 0h đến 8h để vẽ đường cong Sigmoid mượt mà
x_curve = np.linspace(0, 8, 200).reshape(-1, 1)
y_curve = sigmoid(x_curve @ W + b)
plt.plot(x_curve, y_curve, color='red', linewidth=2.5, label='Đường cong Sigmoid (Xác suất Đậu)')

# Lớp 3: Kẻ đường ngưỡng y = 0.5 nằm ngang
plt.axhline(y=0.5, color='gray', linestyle='--', linewidth=1.2, label='Ngưỡng quyết định (0.5)')

# Lớp 4: Đánh dấu 2 sinh viên mới cần dự đoán bằng ngôi sao xanh lá
plt.scatter(x_new, y_new, color='green', marker='*', s=220, zorder=5,
            label='Dự đoán SV mới (2.5h & 5.5h)')

# Trang trí trục và hiển thị
plt.xlabel('Số giờ tự học (giờ)')
plt.ylabel('Xác suất Đậu (y_hat)')
plt.title('Logistic Regression: Dự đoán kết quả thi theo số giờ học')
plt.ylim(-0.1, 1.1)  # Mở rộng nhẹ trục dọc để các chấm ở 0 và 1 không bị dính sát viền khung
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='center right')
plt.show()
