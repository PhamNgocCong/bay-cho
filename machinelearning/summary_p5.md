# Tổng kết Project 5 — Machine Learning (CS 188 Pac-Man, PyTorch v2.0)

Báo cáo tổng hợp kiến trúc mạng nơ-ron, bộ siêu tham số cuối cùng, độ chính xác/loss đạt được và bảng điểm từ `autograder.py` (`d:\DCS188_Pacman\machinelearning\machinelearning`).

---

## 1. Thông tin phiên bản & Tệp đã chỉnh sửa
- **Phiên bản**: CS 188 Machine Learning **PyTorch v2.0** (chạy trên `pacman_env` với Python 3.10.22, `torch==2.14.1+cpu`, `numpy==2.2.6`, `matplotlib==3.10.9`).
- **Tệp đã chỉnh sửa** *(giữ nguyên 100% danh sách `import` gốc theo quy định của Gradescope; không chỉnh sửa `data/`, `backend.py`, `autograder.py`)*:
  - [models.py](machinelearning/models.py): `PerceptronModel`, `RegressionModel`, `DigitClassificationModel`, `LanguageIDModel`, `Convolve`, `DigitConvolutionalModel`, `Attention`.
  - [losses.py](machinelearning/losses.py): `regression_loss`, `digitclassifier_loss`, `languageid_loss`, `digitconvolution_Loss`.
  - [train.py](machinelearning/train.py): `train_perceptron`, `train_regression`, `train_digitclassifier`, `train_languageid`, `Train_DigitConvolution`.

---

## 2. Tổng hợp Kiến trúc mạng & Bộ Siêu tham số

| Câu | Bài toán | Kiến trúc mạng & Hàm kích hoạt | Hàm mất mát | Bộ tối ưu & Siêu tham số |
| :---: | :--- | :--- | :--- | :--- |
| **q1** | Perceptron | 1 tham số `w = Parameter(ones(1, d))`; `forward` tính `tensordot(x, w)`; phân lớp `1` nếu score $\ge 0$ ngược lại `-1` | Cập nhật trực tiếp `w += y * x` khi dự đoán sai | `batch_size = 1`, `shuffle = True`, lặp trong `no_grad()` tới khi hội tụ 100% |
| **q2** | Non-linear Regression ($\sin x$) | MLP 3 lớp: `Linear(1, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 1)` | `mse_loss` | `Adam(lr = 0.01)`, `batch_size = 32`, tối đa 500 epochs *(dừng sớm khi MSE epoch $< 0.005$)* |
| **q3** | Digit Classification (MNIST) | MLP 3 lớp: `Linear(784, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 10)` | `cross_entropy` | `Adam(lr = 0.002)`, `batch_size = 128`, tối đa 15 epochs *(dừng sớm khi `val_acc >= 97.8%`)* |
| **q4** | Language Identification (5 ngôn ngữ) | Simple RNN (`hidden_size = 256`): `input_layer(47, 256)`, `hidden_layer(256, 256)`, `output_layer(256, 5)`, kích hoạt `ReLU`; dùng mặt nạ `mask = x_t.sum(dim=-1, keepdim=True)` để giữ nguyên `h` tại các vị trí padding 0 | `cross_entropy` | `Adam(lr = 0.002)`, `batch_size = 64`, `movedim(x, 0, 1)`, tối đa 20 epochs *(dừng sớm khi `val_acc >= 85%`)* |
| **q5** | Convolutional Network (MNIST) | `Convolve` 2D kernel $3 \times 3$ (vector hóa bằng `.unfold` + `tensordot`, đầu ra $26 \times 26 = 676$) $\to$ `Linear(676, 128) -> ReLU -> Linear(128, 10)` | `cross_entropy` | `Adam(lr = 0.003)`, `batch_size = 32`, tối đa 25 epochs *(dừng sớm khi `val_acc >= 90%`)* |
| **q6** | Causal Self-Attention | `Q, K, V` qua 3 lớp tuyến tính; $\text{scores} = \frac{Q K^T}{\sqrt{d}}$; áp causal mask `masked_fill(mask == 0, -inf)[0]`; `softmax(dim=-1) @ V` | *(Kiểm thử truyền xuôi trực tiếp)* | — |

### Điểm thiết kế nổi bật giúp hội tụ nhanh & ổn định trên CPU
1. **Xử lý padding trong RNN (Q4)**: `LanguageIDDataset.__getitem__` đệm chuỗi về độ dài 10 bằng vector 0 trong khi tập kiểm thử đánh giá theo từng bucket độ dài thật không đệm. Mặt nạ `mask = x_t.sum(dim=-1, keepdim=True)` giúp bỏ qua bước đệm 0 mà vẫn giữ nguyên luồng gradient cho mọi ký tự thật, nâng độ chính xác kiểm thử vượt mốc **85–86%** (ngưỡng yêu cầu 81%).
2. **Vector hóa phép tích chập 2D (Q5)**: Sử dụng trực tiếp phương thức tensor `.unfold(0, k_h, 1).unfold(1, k_w, 1)` kết hợp `tensordot(..., dims=([2, 3], [0, 1]))` giúp tránh hai vòng lặp Python lồng nhau, tăng tốc huấn luyện trên CPU gấp hàng chục lần trong khi bảo toàn hoàn toàn autograd và không thêm bất kỳ dòng `import` nào.

---

## 3. Kết quả độ chính xác / Loss & Bảng điểm Autograder

Lệnh kiểm thử toàn bộ trong môi trường `pacman_env` (chạy trên CPU hoàn tất trong ~75 giây):
```powershell
python autograder.py --no-graphics
```

### Bảng kết quả chi tiết

| Câu hỏi | Bài toán | Ngưỡng yêu cầu | Kết quả đạt được | Điểm |
| :---: | :--- | :---: | :---: | :---: |
| **q1** | Perceptron | 100% train accuracy | **100%** (hội tụ hoàn toàn) | **5 / 5** |
| **q2** | Non-linear Regression | MSE $\le 0.0200$ | **MSE = 0.003241** | **5 / 5** |
| **q3** | Digit Classification (MNIST) | Test acc $\ge 97.0\%$ | **97.80%** | **5 / 5** |
| **q4** | Language Identification (RNN) | Test acc $\ge 81.0\%$ | **85.40%** | **5 / 5** |
| **q5** | Digit Convolution (CNN) | Test acc $\ge 80.0\%$ | **100.00%** | **3 / 3** |
| **q6** | Causal Self-Attention | Khớp đầu ra tham chiếu | **PASS** | **2 / 2** |
| **Tổng cộng** | | **Pass 100%** | | **25 / 25** |

### Log kết quả gốc từ `autograder.py`
```text
Question q1: 5/5  (check_perceptron: PASS)
Question q2: 5/5  (Your final loss is: 0.003241)
Question q3: 5/5  (Your final test set accuracy is: 97.800000%)
Question q4: 5/5  (Your final test set accuracy is: 85.400000%)
Question q5: 3/3  (Your final test set accuracy is: 100.000000%)
Question q6: 2/2  (check_attention: PASS)

Finished at 15:55:03

Provisional grades
==================
Question q1: 5/5
Question q2: 5/5
Question q3: 5/5
Question q4: 5/5
Question q5: 3/3
Question q6: 2/2
------------------
Total: 25/25
```
