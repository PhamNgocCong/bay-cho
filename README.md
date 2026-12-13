# CS 188 Pac-Man Projects — Hướng dẫn thiết lập môi trường

Kho mã nguồn bộ bài tập **UC Berkeley CS 188: Introduction to Artificial Intelligence** (Pac-Man Projects), kèm các thư viện hỗ trợ phân tích thực nghiệm.

---

## 1. Cấu trúc thư mục

> **Lưu ý:** Mỗi project hiện nằm trong thư mục lồng 2 lớp (ví dụ `tutorial/tutorial/`). Khi chạy lệnh, hãy `cd` vào đúng thư mục chứa `autograder.py` / `pacman.py`.

| Project | Đường dẫn mã nguồn | Phiên bản | Mô tả |
| :--- | :--- | :---: | :--- |
| **Project 0 — Tutorial** | `tutorial/tutorial/` | — | Ôn tập Python (`autograder.py`, `addition.py`, `buyLotsOfFruit.py`, `shopSmart.py`). *Không có `pacman.py`*. |
| **Project 1 — Search** | `search/search/` | `v1.004` | Thuật toán tìm kiếm DFS, BFS, UCS, A* (`pacman.py`, `search.py`, `searchAgents.py`). |
| **Project 2 — Multi-Agent** | `multiagent/multiagent/` | `v1.004` | Minimax, Alpha-Beta Pruning, Expectimax (`pacman.py`, `multiAgents.py`). |
| **Project 3 — Reinforcement** | `reinforcement/reinforcement/` | `v1.001` | Value Iteration, Q-Learning, Approximate Q-Learning (`pacman.py`, `gridworld.py`, `qlearningAgents.py`). |
| **Project 4 — Tracking** | `tracking/tracking/` | `v3.000` | Bayes Nets, HMM, Particle Filtering (`busters.py`, `inference.py`). |
| **Project 5 — Machine Learning** | `machinelearning/machinelearning/` | `v2.0` | Perceptron, MLP, RNN, CNN, Attention/GPT bằng **PyTorch** (`models.py`, `train.py`, `losses.py`). |

---

## 2. Câu lệnh kích hoạt môi trường ảo (`pacman_env`)

Sau khi đã tạo môi trường ảo `pacman_env` (Python 3.10) ở thư mục gốc của repo (`DCS188_Pacman`), chạy **chính xác** câu lệnh tương ứng với terminal bạn đang dùng:

### Windows — PowerShell
```powershell
.\pacman_env\Scripts\Activate.ps1
```
> Nếu PowerShell báo lỗi `running scripts is disabled on this system`, hãy chạy lệnh sau **một lần duy nhất** rồi kích hoạt lại:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Windows — Command Prompt (CMD)
```cmd
pacman_env\Scripts\activate.bat
```

### Windows — Git Bash
```bash
source pacman_env/Scripts/activate
```

### macOS / Linux
```bash
source pacman_env/bin/activate
```

### Trường hợp dùng Conda
```bash
conda activate pacman_env
```

Khi kích hoạt thành công, dấu nhắc dòng lệnh sẽ hiển thị tiền tố `(pacman_env)`. Để thoát môi trường ảo, chạy:
```bash
deactivate
# hoặc với Conda:
conda deactivate
```

---

## 3. Hướng dẫn cài đặt lần đầu cho thành viên mới

Các thư viện cần thiết đã được liệt kê trong [requirements.txt](requirements.txt):
- **Cho mã nguồn CS 188**: `numpy`, `matplotlib`, `torch` (bắt buộc cho Project 5 v2.0), và `tkinter` (đi kèm sẵn với Python 3.10 chuẩn).
- **Cho phân tích thực nghiệm**: `pandas`, `seaborn`.

Bạn chỉ cần chọn **một** trong 3 cách dưới đây tùy theo công cụ có sẵn trên máy:

### Cách 1: Dùng `uv` (Khuyên dùng — tự động tải Python 3.10, rất nhanh)
```powershell
# 1. Tạo môi trường ảo pacman_env với Python 3.10
uv venv pacman_env --python 3.10 --seed

# 2. Kích hoạt môi trường (Windows PowerShell)
.\pacman_env\Scripts\Activate.ps1

# 3. Cài đặt toàn bộ thư viện
uv pip install -r requirements.txt
```
*(Nếu chưa có `uv`, có thể cài nhanh bằng PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).*

### Cách 2: Dùng `venv` chuẩn (nếu máy đã cài sẵn Python 3.10)
```powershell
# Windows
py -3.10 -m venv pacman_env
.\pacman_env\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# macOS / Linux
python3.10 -m venv pacman_env
source pacman_env/bin/activate
pip install -r requirements.txt
```

### Cách 3: Dùng Conda (Anaconda / Miniconda)
```bash
conda create -n pacman_env python=3.10 -y
conda activate pacman_env
pip install -r requirements.txt
```

---

## 4. Kiểm tra xác nhận môi trường hoạt động

Sau khi kích hoạt `(pacman_env)`, chạy các lệnh sau để xác nhận mọi thứ hoạt động không lỗi:

### 1) Kiểm tra phiên bản Python & thư viện
```bash
python --version
python -c "import numpy, matplotlib, pandas, seaborn, torch, tkinter; print('OK:', numpy.__version__, matplotlib.__version__, pandas.__version__, seaborn.__version__, torch.__version__)"
```

### 2) Chạy `autograder.py` của Project 0 (Tutorial)
```bash
cd tutorial/tutorial
python autograder.py
```
*(Khi chưa điền lời giải vào `addition.py`, `buyLotsOfFruit.py`, `shopSmart.py`, autograder sẽ chạy xong không lỗi và báo `Total: 0/3`).*

### 3) Chạy thử một ván Pac-Man ở chế độ không đồ họa (`-q`)
Do Project 0 không chứa `pacman.py`, chạy thử tại Project 1 (`search/search`):
```bash
cd ../../search/search
python pacman.py -p GreedyAgent -l mediumClassic -q
```
Nếu muốn mở cửa sổ đồ họa Tkinter để xem Pac-Man chạy, bỏ cờ `-q`:
```bash
python pacman.py -p GreedyAgent -l mediumClassic
```
