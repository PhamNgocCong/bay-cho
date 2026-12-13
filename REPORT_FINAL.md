# BÁO CÁO CUỐI KỲ: NHẬP MÔN TRÍ TUỆ NHÂN TẠO (CS 188 PAC-MAN)

**Đề tài:** Nghiên cứu, Cài đặt các Thuật toán Trí tuệ Nhân tạo Cốt lõi trên Môi trường CS 188 Pac-Man và Thực nghiệm Mở rộng So sánh Hiệu năng trên Ma trận Kích thước Lớn

---

## Tóm tắt

Báo cáo trình bày việc cài đặt bốn phần của bộ bài tập CS 188 Pac-Man [1] (Search, Multiagent Search, Reinforcement Learning, Machine Learning) và một bộ thực nghiệm mở rộng so sánh các thuật toán trên bản đồ tự sinh. Cả bốn phần đạt điểm tối đa của `autograder.py`, tổng 102/100 điểm gồm điểm thưởng.

Ba kết quả chính của phần thực nghiệm:

- Heuristic ALT mở rộng ít nút nhất, nhưng với một truy vấn đơn lẻ lại chậm hơn A\* Manhattan do chi phí tiền xử lý.
- Alpha-Beta chọn cùng hành động với Minimax và mở rộng ít hơn khoảng 30–35% số nút.
- Trên bản đồ 30×30, Approximate Q-Learning thắng 28/30 ván sau 10 episodes huấn luyện, trong khi Tabular Q-Learning chưa thắng ván nào sau 100 episodes.

## Chương 1: Giới thiệu bài toán và Phân công công việc

### 1.1. Bối cảnh và mục tiêu nghiên cứu

Bộ bài tập **UC Berkeley CS 188: Introduction to Artificial Intelligence (Pac-Man Projects)** [1] giúp trực quan hóa và kiểm chứng các nền tảng của Trí tuệ Nhân tạo (AI) [2]. Trong môi trường mê cung Pac-Man, tác tử (agent) phải liên tục giải quyết các bài toán từ cơ bản đến phức tạp: tìm đường đi ngắn nhất qua mê cung có chướng ngại vật, lập kế hoạch đối kháng trước nhiều đối thủ có chiến lược hoặc di chuyển ngẫu nhiên, học chính sách tối ưu thông qua tương tác thử-sai trong môi trường bất định, và xây dựng các mô hình học sâu bằng PyTorch để phân loại dữ liệu hình ảnh và ngôn ngữ.

Báo cáo có hai mục tiêu:

1. **Hoàn thiện và kiểm chứng bốn phần cốt lõi:** Project 1 (Search), Project 2 (Multiagent Search), Project 3 (Reinforcement Learning) và Project 5 (Machine Learning, PyTorch), bằng hệ thống chấm tự động `autograder.py`.
2. **Thực nghiệm mở rộng (`extension_benchmark`):** sinh các bản đồ lớn, đo điểm, tỷ lệ thắng, số nút, thời gian và bộ nhớ, rồi phân tích ưu nhược điểm của từng nhóm thuật toán.

Project 0 (Tutorial) và Project 4 (Tracking) nằm ngoài phạm vi báo cáo.

### 1.2. Môi trường thực thi và cấu trúc mã nguồn

Mã nguồn các học phần cốt lõi được phát triển trong môi trường ảo `pacman_env` với **Python 3.10.22** (quản lý bằng `uv`). Số liệu thực nghiệm mở rộng ở mục 3.3–3.5 được đo trên Linux với **Python 3.12.3**, `numpy 2.5.4`, `matplotlib 3.11.2`, `pandas 3.0.6` và `seaborn 0.13.2`. Bộ `autograder.py` của Project 1, 2, 3 và 5 cũng đã được chạy lại trên môi trường này (Project 5 dùng `torch 2.15.0`, chạy trên CPU) và đạt cùng tổng điểm. Các học phần cốt lõi giữ nguyên hoàn toàn cấu trúc khung và tệp chấm điểm gốc, trong khi phần mở rộng được tổ chức độc lập tại thư mục `extension_benchmark/` (`map_generator.py`, `run_experiments.py`, `plot_results.py`, `layouts/`, `results/`, `charts/`).

### 1.3. Bảng phân công thành viên

Bảng: Phân công công việc

| STT | Họ và tên | MSSV | Lớp | Nhiệm vụ phụ trách |
| :-: | :--- | :---: | :---: | :--- |
| 1 | Nguyễn Thành Đạt | 24020436 | AIT2004_7 | Project 1 (Search): DFS, BFS, UCS, A\*, bài toán Corners và hai heuristic; Project 2 (Multiagent): Reflex, Minimax, Alpha-Beta, Expectimax, hàm đánh giá |
| 2 | Khuất Mạnh Hiểu | 24020500 | AIT2004_7 | Project 3 (Reinforcement Learning): Value Iteration, Prioritized Sweeping, Q-Learning; Project 5 (Machine Learning): Perceptron, MLP, RNN, CNN, Self-Attention |
| 3 | Phạm Ngọc Công | 24020420 | AIT2004_7 | Thực nghiệm mở rộng (sinh bản đồ, chạy benchmark, vẽ biểu đồ) và biên soạn báo cáo |

---

## Chương 2: Triển khai và Kết quả kiểm thử 4 Học phần Cốt lõi (P1, P2, P3, P5)

### 2.1. Project 1 — Search (Tìm kiếm trong không gian trạng thái)

#### 2.1.1. Thiết kế thuật toán và cấu trúc dữ liệu
Các thuật toán tìm kiếm tổng quát được cài đặt trong `search/search/search.py` theo chuẩn **Graph Search** (lưu tập `visited = set()` đánh dấu khi mở rộng nút, tránh lặp chu trình và chỉ gọi `isGoalState` khi lấy nút ra khỏi biên `frontier` để bảo toàn tính tối ưu):
- **DFS (`depthFirstSearch` — Q1)**: Dùng ngăn xếp LIFO (`util.Stack`). Tiết kiệm số nút mở rộng trong một số nhánh nhưng không đảm bảo đường đi ngắn nhất (`mediumMaze`: độ dài nghiệm 130 bước, mở rộng 146 nút).
- **BFS (`breadthFirstSearch` — Q2)**: Dùng hàng đợi FIFO (`util.Queue`). Tìm được nghiệm tối ưu ít bước nhất khi chi phí bước đồng nhất (`mediumMaze`: 68 bước, 269 nút).
- **UCS (`uniformCostSearch` — Q3)**: Dùng hàng đợi ưu tiên (`util.PriorityQueue`) sắp theo tổng chi phí tích lũy $g(n)$. Đảm bảo tối ưu với mọi trọng số không âm (vượt qua kiểm tra biên `ucs_5_goalAtDequeue`).
- **A\* Search (`aStarSearch` — Q4)**: Dùng `util.PriorityQueue` với hàm đánh giá $f(n) = g(n) + h(n)$. Trên `mediumMaze` với `manhattanHeuristic`, A\* giữ nguyên độ dài tối ưu 68 bước nhưng giảm số nút mở rộng từ 269 xuống còn 221 nút.

Các bài toán chuyên biệt và hàm heuristic trong `search/search/searchAgents.py`:
- **CornersProblem (Q5)**: Biểu diễn trạng thái hashable dạng `state = (position, visitedCorners)` với `visitedCorners` là tuple 4 phần tử `bool` ứng với 4 góc. Đạt đích khi `all(visitedCorners)` đúng (`tinyCorner`: 28 bước).
- **Corners Heuristic (Q6)**: Thiết kế bằng phương pháp **Exact Manhattan TSP** trên bài toán thư giãn (bỏ toàn bộ tường). Với tập góc chưa thăm $U$ ($|U| \le 4$, tối đa $4! = 24$ hoán vị), hàm tính chính xác đường đi Manhattan ngắn nhất từ vị trí hiện tại qua tất cả các góc trong $U$:
  h(s) = min theo mọi thứ tự π của U của [ d(pos, π₁) + Σ d(πᵢ, πᵢ₊₁) ], với d là khoảng cách Manhattan.
  Vì là chi phí tối ưu chính xác của bài toán thư giãn, heuristic đảm bảo **100% admissible và consistent**, chỉ mở rộng **741 nút** trên `mediumCorners` (ngưỡng yêu cầu $\le 1200$).
- **Food Heuristic (Q7)**: Sử dụng khoảng cách mê cung thực tế lớn nhất đến các hạt thức ăn còn lại $h(p, F) = \max_{f \in F} d_{\text{maze}}(p, f)$. Để đạt tốc độ cao trên CPU, mỗi tọa độ thức ăn $f$ chỉ chạy BFS đúng **1 lần duy nhất** trên lưới tường và lưu bảng khoảng cách vào `problem.heuristicInfo['foodDist'][f]`, cho phép tra cứu $O(1)$. Heuristic vừa admissible vừa consistent (mỗi bước đi giảm khoảng cách mê cung tới mọi hạt tối đa 1), vượt qua 17/17 bài kiểm tra tính chất và chỉ mở rộng **4,137 nút** trên `trickySearch` (vượt xa ngưỡng thưởng khắt khe nhất $\le 7,000$, đạt **5/4 điểm**).
- **Suboptimal Search (Q8)**: `AnyFoodSearchProblem.isGoalState` kiểm tra `self.food[x][y]`, kết hợp `search.bfs` trong `ClosestDotSearchAgent.findPathToClosestDot` (trên `bigSearch`: thắng với chi phí 350 bước, điểm 2,360).

#### 2.1.2. Bảng điểm `autograder.py` — Project 1

Bảng: Kết quả autograder của Project 1

| Câu hỏi | Nội dung | Chỉ số thực tế nổi bật | Điểm đạt được |
| :---: | :--- | :--- | :---: |
| q1 | Depth-First Search | `mediumMaze`: 130 bước, 146 nút | 3 / 3 |
| q2 | Breadth-First Search | `mediumMaze`: 68 bước, 269 nút | 3 / 3 |
| q3 | Uniform Cost Search | Pass 10/10 test (gồm `ucs_5_goalAtDequeue`) | 3 / 3 |
| q4 | A\* Search | `mediumMaze`: 68 bước, 221 nút | 3 / 3 |
| q5 | Finding All the Corners | `tinyCorner`: 28 bước | 3 / 3 |
| q6 | Corners Heuristic | `mediumCorners`: 106 bước, **741 nút** ($\le 1200$) | 3 / 3 |
| q7 | Eating All The Dots | `trickySearch`: **4,137 nút** ($\le 7000$), pass 17/17 test | **5 / 4** *(+1 thưởng)* |
| q8 | Suboptimal Search | Pass 13/13 `closest_dot` test | 3 / 3 |
| **Tổng cộng** | **Project 1 — Search** | **Pass 100% + điểm thưởng** | **26 / 25** |

---

### 2.2. Project 2 — Multiagent Search (Tìm kiếm đối kháng và bất định)

#### 2.2.1. Thiết kế tác tử và các ràng buộc kỹ thuật
Toàn bộ 5 câu hỏi được cài đặt gọn trong `multiagent/multiagent/multiAgents.py`:
- **Reflex Agent (Q1)**: Đánh giá trạng thái kế tiếp bằng tổ hợp điểm hiện tại, phạt nhẹ `-10` cho hành động `STOP`, lực hút nghịch đảo khoảng cách Manhattan tới thức ăn gần nhất `+10 / (minFoodDist + 1)`, ưu tiên săn ma hoảng sợ (`+100 / (dist + 1)` khi `scaredTime > dist`) và phạt cực nặng `-10000` nếu áp sát ma thường (`dist <= 1`). Đạt **10/10 thắng** trên `openClassic`, điểm trung bình **1,249.6**.
- **Minimax (Q2)**: Xử lý chuẩn quy ước 1 ply nhiều tác tử (`nextAgent = (agentIndex + 1) % numAgents`; chỉ tăng `depth` lên 1 khi `nextAgent == 0`). Nút Pac-Man (`agentIndex == 0`) lấy cực đại, các nút ma (`agentIndex >= 1`) lấy cực tiểu.
- **Alpha-Beta Pruning (Q3)**: Kế thừa cơ chế nhiều ma của Minimax và tuân thủ tuyệt đối 2 ràng buộc CS 188: (i) **không cắt tỉa khi bằng nhau** (chỉ cắt khi `v > beta` ở nút MAX và `v < alpha` ở nút MIN); (ii) **sinh nút lười** (`generateSuccessor` chỉ được gọi ngay trước lời gọi đệ quy trong vòng lặp, đảm bảo không mở rộng nhánh đã cắt). Khớp chính xác 34/34 bài kiểm tra thứ tự duyệt cây.
- **Expectimax (Q4)**: Mô hình hóa mỗi con ma là nút cơ hội (CHANCE) chọn đều ngẫu nhiên giữa các bước đi hợp lệ: giá trị nút bằng trung bình cộng giá trị kỳ vọng của toàn bộ nhánh con.
- **Better Evaluation Function (Q5)**: Hàm đánh giá trạng thái trực tiếp cho `ExpectimaxAgent(depth=2)` kết hợp hài hòa 5 nhóm đặc trưng:
  - Trạng thái kết thúc: `+1e6 + score` (thắng), `-1e6 + score` (thua).
  - Nền điểm trò chơi `currentGameState.getScore()`.
  - Thức ăn: `+10.0 / (minFoodDist + 1.0) - 4.0 * len(foodList)`.
  - Viên năng lượng (capsule): `-20.0 * len(capsules)` cộng `+3.0 / (minCapDist + 1.0)` khi còn ma thường.
  - Ma thường & ma hoảng sợ: thưởng `+150.0 / (dist + 1.0)` nếu `scaredTimer > dist`; phạt `-500` (`dist <= 1`), `-15` (`dist == 2`), `-2.0 / dist` (`dist > 2`) đối với ma thường.
  - Trên `smallClassic` (10 ván), đạt **10/10 thắng**, điểm trung bình **1,360.8**, thời gian ~4 giây (0 timeout).

#### 2.2.2. Bảng điểm `autograder.py` — Project 2

Bảng: Kết quả autograder của Project 2

| Câu hỏi | Tác tử / Hàm đánh giá | Kết quả kiểm thử nổi bật | Điểm đạt được |
| :---: | :--- | :--- | :---: |
| q1 | `ReflexAgent` | `openClassic`: **10/10 thắng**, điểm TB **1,249.6** | 4 / 4 |
| q2 | `MinimaxAgent` | Pass 34/34 test (nhiều ma, nhiều độ sâu) | 5 / 5 |
| q3 | `AlphaBetaAgent` | Pass 34/34 test (khớp tuyệt đối thứ tự duyệt & cắt tỉa) | 5 / 5 |
| q4 | `ExpectimaxAgent` | Pass 17/17 test (nhiều ma, nút cơ hội đều) | 5 / 5 |
| q5 | `betterEvaluationFunction` | `smallClassic`: **10/10 thắng**, điểm TB **1,360.8**, 0 timeout | 6 / 6 |
| **Tổng cộng** | **Project 2 — Multiagent Search** | **Pass 100%** | **25 / 25** |

---

### 2.3. Project 3 — Reinforcement Learning (Học tăng cường)

#### 2.3.1. Thuật toán MDP, Q-Learning và Phân tích tham số Gridworld
Cài đặt trong `valueIterationAgents.py`, `analysis.py` và `qlearningAgents.py`:
- Batch Value Iteration (Q1): cập nhật theo lô, tính toàn bộ bảng `newValues` (V_{k+1}) chỉ từ V_{k} hiện có qua phương trình Bellman, rồi mới gán `self.values = newValues`:
:: Q_{k}(s, a) = Σ_{s′} T(s, a, s′) · [R(s, a, s′) + γ · V_{k}(s′)]
:: V_{k+1}(s) = max_{a} Q_{k}(s, a)
- **Prioritized Sweeping Value Iteration (Q4 — Điểm thưởng)**: Xây dựng tập tiền nhiệm `predecessors[s]`, đẩy các trạng thái vào `util.PriorityQueue` với độ ưu tiên `-|V(s) - max_a Q(s,a)|`, liên tục pop trạng thái có sai số Bellman lớn nhất để cập nhật tại chỗ và lan truyền ngược tới các trạng thái tiền nhiệm có sai số vượt ngưỡng `theta`.
- Tabular Q-Learning và Epsilon-Greedy (Q5, Q6, Q8): lưu Q(s, a) bằng `util.Counter` (mặc định `0.0`), xử lý đúng trạng thái kết thúc (trả về `0.0` cho giá trị và `None` cho hành động), phá hòa ngẫu nhiên bằng `random.choice`, khám phá bằng `util.flipCoin(self.epsilon)` và cập nhật trực tuyến theo công thức:
:: Q(s, a) ← (1 − α) · Q(s, a) + α · [r + γ · max_{a′} Q(s′, a′)]
Trên `smallGrid`, `PacmanQAgent` sau 2,000 ván huấn luyện thắng 100/100 ván (điểm trung bình 500.68).
- Approximate Q-Learning (Q9): biểu diễn hàm giá trị tuyến tính Q(s, a) = Σ w_{i} · f_{i}(s, a) và cập nhật trọng số theo sai số TD δ:
:: δ = r + γ · max_{a′} Q(s′, a′) − Q(s, a)
:: w_{i} ← w_{i} + α · δ · f_{i}(s, a)
- **Các bộ tham số Gridworld trong `analysis.py` (Q2, Q3, Q7)**:
  - `question2` (`bridgeGrid`): giữ `discount = 0.9`, giảm `noise = 0.0` để triệt tiêu nguy cơ trượt xuống vực `-100`, giúp agent đi qua cầu tới `+10`.
  - `question3a` (lối ra gần `+1`, chấp nhận vách đá `-10`): `(discount=0.2, noise=0.0, livingReward=0.0)`.
  - `question3b` (lối ra gần `+1`, tránh vách đá `-10`): `(discount=0.3, noise=0.2, livingReward=0.0)`.
  - `question3c` (lối ra xa `+10`, chấp nhận vách đá `-10`): `(discount=0.9, noise=0.0, livingReward=0.0)`.
  - `question3d` (lối ra xa `+10`, tránh vách đá `-10`): `(discount=0.9, noise=0.2, livingReward=0.0)`.
  - `question3e` (tránh mọi lối ra, không bao giờ kết thúc): `(discount=0.9, noise=0.0, livingReward=10.0)`.
  - `question7` (Q-Learning vượt cầu trong 50 episodes): `'NOT POSSIBLE'` vì không tồn tại cặp $(\epsilon, \alpha)$ nào đảm bảo vừa đủ khám phá qua cầu vừa tránh rơi vực `-100` để hội tụ với xác suất $> 99\%$ chỉ sau 50 episodes.

#### 2.3.2. Bảng điểm `autograder.py` — Project 3

Bảng: Kết quả autograder của Project 3

| Câu hỏi | Nội dung | Kết quả kiểm thử nổi bật | Điểm đạt được |
| :---: | :--- | :--- | :---: |
| q1 | `ValueIterationAgent` | Pass 4/4 gridworld test (batch update) | 5 / 5 |
| q2 | Bridge Crossing (`analysis.py`) | `discount=0.9, noise=0.0` | 1 / 1 |
| q3 | DiscountGrid Policies (`analysis.py`) | Pass 6/6 test (`3a`–`3e`) | 6 / 6 |
| q4 | `PrioritizedSweepingValueIterationAgent` | Pass 4/4 test *(Extra Credit)* | **1 / 0** *(+1 thưởng)* |
| q5 | `QLearningAgent` | Pass 4/4 test | 5 / 5 |
| q6 | Epsilon-Greedy (`getAction`) | Pass 4/4 test | 2 / 2 |
| q7 | Bridge Crossing Revisited (`analysis.py`) | `'NOT POSSIBLE'` | 1 / 1 |
| q8 | `PacmanQAgent` | `smallGrid`: **100/100 thắng**, điểm TB **500.68** | 1 / 1 |
| q9 | `ApproximateQAgent` | Pass 5/5 test (gồm `5-coord-extractor.test`) | 4 / 4 |
| **Tổng cộng** | **Project 3 — Reinforcement Learning** | **Pass 100% + điểm thưởng** | **26 / 25** |

---

### 2.4. Project 5 — Machine Learning (Học máy và Mạng nơ-ron PyTorch v2.0)

#### 2.4.1. Kiến trúc mạng và siêu tham số
Phiên bản học kỳ sử dụng **PyTorch v2.0** (`models.py`, `losses.py`, `train.py`; giữ nguyên tuyệt đối các dòng `import` gốc). Các mô hình được thiết kế gọn để huấn luyện được trên CPU:

Bảng: Kiến trúc mạng và siêu tham số của Project 5

| Câu | Bài toán | Kiến trúc mạng & Hàm kích hoạt | Hàm mất mát | Bộ tối ưu & Siêu tham số |
| :---: | :--- | :--- | :--- | :--- |
| q1 | Perceptron | `w = Parameter(ones(1, d))`; `forward` tính `tensordot`; nhãn `1` nếu score $\ge 0$ ngược lại `-1` | Cập nhật trực tiếp `w += y * x` khi dự đoán sai | `batch_size=1`, `shuffle=True`, lặp trong `no_grad()` tới hội tụ 100% |
| q2 | Non-linear Regression ($\sin x$) | MLP 3 lớp: `Linear(1, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 1)` | `mse_loss` | `Adam(lr=0.01)`, `batch_size=32`, tối đa 500 epochs (dừng sớm khi MSE $< 0.005$) |
| q3 | Digit Classification (MNIST) | MLP 3 lớp: `Linear(784, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 10)` | `cross_entropy` | `Adam(lr=0.002)`, `batch_size=128`, tối đa 15 epochs (dừng sớm khi `val_acc >= 97.8%`) |
| q4 | Language Identification (RNN) | Simple RNN (`hidden_size=256`): `input_layer(47, 256)`, `hidden_layer(256, 256)`, `output_layer(256, 5)`, `ReLU`; dùng mặt nạ `mask = x_t.sum(dim=-1, keepdim=True)` để giữ nguyên `h` tại các vị trí đệm 0 của `DataLoader` | `cross_entropy` | `Adam(lr=0.002)`, `batch_size=64`, `movedim(x, 0, 1)`, tối đa 20 epochs (dừng sớm khi `val_acc >= 85%`) |
| q5 | Digit Convolution (CNN) | `Convolve` 2D kernel $3 \times 3$ vector hóa bằng `.unfold` + `tensordot` (đầu ra $26 \times 26 = 676$) $\to$ `Linear(676, 128) -> ReLU -> Linear(128, 10)` | `cross_entropy` | `Adam(lr=0.003)`, `batch_size=32`, tối đa 25 epochs (dừng sớm khi `val_acc >= 90%`) |
| q6 | Causal Self-Attention | `Q, K, V` tuyến tính; `scores = (Q @ K^T) / sqrt(d)`; áp causal mask `-inf`; `softmax(dim=-1) @ V` | *(Kiểm thử truyền xuôi trực tiếp)* | — |

#### 2.4.2. Bảng điểm `autograder.py` — Project 5

Bảng: Kết quả autograder của Project 5

| Câu hỏi | Bài toán | Ngưỡng yêu cầu | Kết quả đạt được | Điểm đạt được |
| :---: | :--- | :---: | :---: | :---: |
| q1 | Perceptron | 100% train accuracy | **100%** (hội tụ hoàn toàn) | 5 / 5 |
| q2 | Non-linear Regression | MSE $\le 0.0200$ | **MSE = 0.003241** | 5 / 5 |
| q3 | Digit Classification (MNIST) | Test accuracy $\ge 97.0\%$ | **97.80%** | 5 / 5 |
| q4 | Language Identification (RNN) | Test accuracy $\ge 81.0\%$ | **85.40%** | 5 / 5 |
| q5 | Digit Convolution (CNN) | Test accuracy $\ge 80.0\%$ | **100.00%** | 3 / 3 |
| q6 | Causal Self-Attention | Khớp đầu ra tham chiếu | **PASS** | 2 / 2 |
| **Tổng cộng** | **Project 5 — Machine Learning** | **Pass 100%** | | **25 / 25** |

---

### 2.5. Tổng hợp điểm kiểm thử toàn bộ 4 học phần cốt lõi

Bảng: Tổng hợp điểm bốn phần cốt lõi

| Học phần | Nội dung chính | Điểm đạt / Tối đa | Tỷ lệ hoàn thành |
| :--- | :--- | :---: | :---: |
| Project 1 — Search | DFS, BFS, UCS, A\*, Corners/Food Heuristics, ClosestDot | **26 / 25** | 104% *(+1 thưởng Q7)* |
| Project 2 — Multiagent Search | Reflex, Minimax, Alpha-Beta Pruning, Expectimax, Evaluation Fn | **25 / 25** | 100% |
| Project 3 — Reinforcement Learning | Value Iteration, Prioritized Sweeping, Q-Learning, Approximate Q | **26 / 25** | 104% *(+1 thưởng Q4)* |
| Project 5 — Machine Learning | Perceptron, MLP, RNN, CNN, Causal Self-Attention (PyTorch v2.0) | **25 / 25** | 100% |
| **Tổng cộng 4 học phần** | | **102 / 100** | **100% (+2 điểm thưởng)** |

---

### 2.6. Độ phức tạp của các thuật toán

Ký hiệu: V, E là số trạng thái và cạnh; L là độ dài đường đi; F là số hạt thức ăn; b là hệ số nhánh (b_p của Pac-Man, b_g của ma); g là số ma; d là độ sâu; S, A là số trạng thái và hành động; k là số vòng lặp.

Bảng: Độ phức tạp của các thuật toán chính

| Thuật toán | Thời gian | Bộ nhớ phụ trợ |
| :--- | :---: | :---: |
| DFS, BFS | O((V+E)·L) | O(E·L) |
| UCS, A\* | O((V+E)·(log E + L)) | O(E·L) |
| Corners heuristic | O(4!·4), hằng số | O(1) |
| Food heuristic | BFS một lần O(V) mỗi hạt; mỗi lần gọi O(F) | O(F·V) |
| Minimax, Expectimax | O((b_p·b_g^g)^d) | O(d·(g+1)·b) |
| Alpha-Beta | Xấu nhất như Minimax; tốt hơn khi thứ tự nhánh thuận lợi | O(d·(g+1)·b) |
| Value Iteration | O(k·S·A·S′) | O(S) |
| Q-Learning (một lần cập nhật) | O(A), cộng chi phí trích đặc trưng nếu xấp xỉ | O(số cặp (s,a)) hoặc O(số đặc trưng) |

Hệ số L ở các thuật toán tìm kiếm đến từ việc sao chép danh sách hành động mỗi lần đưa nút vào biên.

---

## Chương 3: Thực nghiệm mở rộng trên bản đồ lớn

### 3.1. Thiết kế thực nghiệm

Hình dưới đây tóm tắt quy trình: sinh bản đồ, chạy ba nhóm thực nghiệm trong ba tiến trình riêng, ghi CSV, rồi vẽ biểu đồ.

![Quy trình thực nghiệm](extension_benchmark/charts/pipeline.png)

Hình: Quy trình thực nghiệm mở rộng.

Script `map_generator.py` sinh mê cung bằng Randomized DFS (Recursive Backtracker), đục thêm tường theo tham số `loop_ratio` và kiểm tra liên thông bằng BFS. Ba bản đồ tự sinh được dùng cùng hai bản đồ có sẵn.

Bảng: Các bản đồ dùng trong thực nghiệm

| Tên bản đồ | Kích thước | Số ma (`G`) | Số capsule (`o`) | Số thức ăn (`.`) | Đặc điểm hình học & Mục đích thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `large_25x25` | $25 \times 25$ | 0 | 0 | 19 | Mê cung `loop_ratio=0.12`, nhiều hành lang cụt sâu, 3 cụm thức ăn + đích `(1,1)`. Dùng cho Nhóm Search (P1). |
| `xlarge_35x35` | $35 \times 35$ | 0 | 0 | 25 | Mê cung lớn `loop_ratio=0.12`, hành lang cụt dài hơn, 4 cụm thức ăn + đích `(1,1)`. Kiểm chứng độ tăng chi phí tìm kiếm khi diện tích tăng gần 2 lần. |
| `complex_ghosts_30x30` | $30 \times 30$ | 4 | 4 | 60 | Mê cung mở có vòng lặp (`loop_ratio=0.38`), 4 ma cách xa `P` ($\ge 10$ bước Manhattan), 4 capsule gần 4 góc, 6 cụm thức ăn. Dùng cho Nhóm Multiagent (P2) & khả năng mở rộng RL (P3). |
| `smallClassic` *(đối chiếu)* | $20 \times 7$ | 2 | 2 | 55 | Kịch bản ván đấu hoàn chỉnh đến thắng/thua để đo trực tiếp `Win Rate (%)` cho cả 5 tác tử Multiagent (gồm `Alpha-Beta d=3`). |
| `smallGrid` *(đối chiếu)* | $7 \times 7$ | 1 | 0 | 2 | Kịch bản chuẩn theo dõi đầy đủ đường cong hội tụ 0–1,000 episodes giữa Tabular và Approximate Q-Learning. |

### 3.2. Độ đo và điều kiện đo

Điểm và tỷ lệ thắng lấy theo luật chấm điểm của trò chơi; riêng nhóm Search dùng điểm quy đổi từ độ dài đường đi. Số nút mở rộng lấy từ `problem._expanded` ở Search, từ số lần gọi `generateSuccessor` ở Multiagent, và là số mục Q hoặc trọng số khác 0 ở RL.

Thời gian đo bằng `time.perf_counter()` và bộ nhớ đo bằng `tracemalloc`, ở hai lượt chạy riêng vì `tracemalloc` làm chậm chương trình. Thời gian của ALT gồm cả tiền xử lý, thời gian của RL chỉ tính huấn luyện.

Search chạy 20 lượt; Multiagent chạy 20 ván đầy đủ trên `smallClassic`; RL thử 100 ván trên `smallGrid` và 30 ván trên 30×30, với một seed huấn luyện.

### 3.3. Nhóm Search (P1)

ALT [3] mở rộng ít nút nhất trên cả hai bản đồ nhưng không phải phương án nhanh nhất cho một truy vấn.

Bảng: Kết quả nhóm Search, trung bình 20 lượt

| Bản đồ | Thuật toán | Độ dài | Số nút | Thời gian (ms) | Bộ nhớ (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `large_25x25` | DFS | 158 | 205 | 0.51 | 44.9 |
| `large_25x25` | BFS | 64 | 244 | 0.56 | 25.2 |
| `large_25x25` | UCS | 64 | 244 | 0.61 | 25.2 |
| `large_25x25` | A\* (Manhattan) | 64 | 196 | 0.52 | 25.5 |
| `large_25x25` | A\* (ALT Landmark) | 64 | 72 | 1.15 | 47.6 |
| `xlarge_35x35` | DFS | 166 | 252 | 0.58 | 46.8 |
| `xlarge_35x35` | BFS | 78 | 619 | 1.43 | 65.8 |
| `xlarge_35x35` | UCS | 78 | 619 | 1.63 | 66.2 |
| `xlarge_35x35` | A\* (Manhattan) | 78 | 367 | 1.02 | 73.8 |
| `xlarge_35x35` | A\* (ALT Landmark) | 78 | 87 | 2.24 | 155.0 |

![Số nút và thời gian](extension_benchmark/charts/search_nodes_time.png)

Hình: Số nút mở rộng và thời gian chạy của năm thuật toán tìm kiếm.

![Độ dài đường đi và bộ nhớ](extension_benchmark/charts/search_path_memory.png)

Hình: Độ dài đường đi và bộ nhớ đỉnh của năm thuật toán tìm kiếm.

DFS cho đường đi dài hơn gấp đôi đường ngắn nhất, còn BFS và UCS mở rộng cùng số nút vì mỗi bước có chi phí bằng 1. Manhattan giảm số nút so với BFS và UCS nhưng không biết vị trí tường nên vẫn phải dò nhiều ngõ cụt.

ALT dùng khoảng cách thật từ các điểm mốc và bất đẳng thức tam giác nên ước lượng sát hơn mà vẫn tìm đúng đường ngắn nhất. Đổi lại, nó phải BFS từ các mốc trước, nên khi chỉ tìm một lần thì tổng thời gian và bộ nhớ cao hơn Manhattan.

### 3.4. Nhóm Multiagent (P2)

Alpha-Beta cho cùng chuỗi hành động với Minimax ở mọi ván đã so và mở rộng ít nút hơn.

Bảng: Chi phí tính toán trên complex_ghosts_30x30

| Kịch bản | Tác tử | Số nút | Thời gian (s) | Bộ nhớ (MB) |
| :--- | :---: | :---: | :---: | :---: |
| 4 ma, 4 bước | Reflex | 14 | 0.004 | 0.030 |
| 4 ma, 4 bước | Minimax (d=2) | 18,176 | 2.365 | 0.051 |
| 4 ma, 4 bước | Alpha-Beta (d=2) | 12,436 | 1.626 | 0.051 |
| 4 ma, 4 bước | Expectimax (d=2) | 18,176 | 2.387 | 0.051 |
| 2 ma, 6 bước | Reflex | 20 | 0.005 | 0.028 |
| 2 ma, 6 bước | Minimax (d=2) | 2,189 | 0.307 | 0.043 |
| 2 ma, 6 bước | Alpha-Beta (d=2) | 1,524 | 0.206 | 0.043 |
| 2 ma, 6 bước | Alpha-Beta (d=3) | 11,990 | 1.616 | 0.056 |
| 2 ma, 6 bước | Expectimax (d=2) | 2,189 | 0.311 | 0.043 |

Bảng: Chất lượng chơi trên smallClassic, 20 ván, 2 ma

| Tác tử | Điểm (± độ lệch chuẩn) | Thắng (%) | Số bước | Số nút | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Reflex | 1,330 ± 558 | 80 | 112 | 376 | 0.03 |
| Minimax (d=2) | 1,371 ± 516 | 80 | 112 | 15,139 | 0.57 |
| Alpha-Beta (d=2) | 1,371 ± 516 | 80 | 112 | 9,845 | 0.36 |
| Alpha-Beta (d=3) | 1,415 ± 483 | 85 | 126 | 58,908 | 2.10 |
| Expectimax (d=2) | 1,540 ± 342 | 90 | 110 | 14,555 | 0.53 |

![Hiệu năng multiagent](extension_benchmark/charts/multiagent_comparison.png)

Hình: Số nút, thời gian, điểm và tỷ lệ thắng của năm cấu hình multiagent.

Các ván trên 30×30 bị dừng sau 4–6 bước, nên chỉ dùng để so chi phí. Tăng từ 2 lên 4 ma làm số nút của Minimax tăng hơn 8 lần.

Tăng độ sâu từ 2 lên 3 làm số nút tăng khoảng 6 lần. Điểm trung bình tăng ít so với độ lệch chuẩn, nên 20 ván chưa đủ để khẳng định độ sâu 3 tốt hơn.

Expectimax có điểm và tỷ lệ thắng cao nhất, phù hợp với việc ma đi ngẫu nhiên, nhưng chênh lệch này cũng chưa đủ lớn để kết luận chắc chắn.

### 3.5. Nhóm Reinforcement Learning (P3)

Approximate Q-Learning đạt kết quả tốt sau rất ít episodes; Tabular Q-Learning [4] cần nhiều hơn và không mở rộng được lên bản đồ lớn.

Bảng: Quá trình học trên smallGrid, 100 ván thử

| Episodes | Tab. điểm | Tab. thắng % | Tab. mục Q | Approx. điểm | Approx. thắng % | Approx. trọng số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | -509 | 0 | 0 | -509 | 0 | 0 |
| 25 | -509 | 0 | 205 | 251 | 75 | 4 |
| 100 | -511 | 0 | 660 | 251 | 75 | 4 |
| 400 | -221 | 29 | 2,308 | 251 | 75 | 4 |
| 600 | -49 | 46 | 3,014 | 251 | 75 | 4 |
| 1,000 | 242 | 75 | 3,886 | 251 | 75 | 4 |

Bảng: Quá trình học trên complex_ghosts_30x30, 30 ván thử

| Episodes | Tab. điểm | Tab. thắng % | Tab. mục Q | Approx. điểm | Approx. thắng % | Approx. trọng số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | -605 | 0 | 0 | -605 | 0 | 0 |
| 10 | -633 | 0 | 763 | 833 | 93 | 4 |
| 50 | -601 | 0 | 3,616 | 833 | 93 | 4 |
| 100 | -623 | 0 | 7,307 | 833 | 93 | 4 |

Bảng: Chi phí huấn luyện ở mốc cuối

| Bản đồ | Thuật toán | Episodes | Thời gian (s) | Bộ nhớ đỉnh (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `smallGrid` | Tabular Q-Learning | 1,000 | 5.88 | 3.067 |
| `smallGrid` | Approximate Q-Learning | 1,000 | 4.65 | 0.007 |
| `complex_ghosts_30x30` | Tabular Q-Learning | 100 | 17.97 | 20.319 |
| `complex_ghosts_30x30` | Approximate Q-Learning | 100 | 9.65 | 0.035 |

![Đường cong học](extension_benchmark/charts/rl_learning_curve.png)

Hình: Đường cong học và số tham số của hai phương pháp Q-Learning.

Tabular tổng quát hóa kém vì mỗi trạng thái là toàn bộ bàn chơi (Pac-Man, 4 ma, từng hạt thức ăn). Trên 30×30, khi thử, tác tử hầu như chỉ gặp trạng thái chưa học và chọn hành động ngẫu nhiên. Approximate dùng 4 trọng số chung cho mọi trạng thái, nên quy tắc học được ở một vị trí áp dụng được ở vị trí khác.

Giới hạn số bước khi thử ảnh hưởng mạnh đến tỷ lệ thắng. Một ván thắng trên 30×30 thường cần khoảng 170–210 bước, nên giới hạn thử là 500 bước (huấn luyện vẫn là 80 bước). Nếu cắt ở 120 bước, phần lớn ván bị dừng giữa chừng.

### 3.6. Giới hạn của thực nghiệm

Các con số trên đến từ một máy, một bộ bản đồ và số ván còn nhỏ; riêng RL chỉ dùng một seed huấn luyện. Thời gian và bộ nhớ sẽ khác trên máy khác. Các nhận xét nên được hiểu trong phạm vi này, chưa phải kết luận tổng quát về thuật toán.

---

## Chương 4: Kết luận và hướng phát triển

### 4.1. Kết luận

- Bốn phần cốt lõi đạt điểm tối đa của `autograder.py` (102/100 gồm điểm thưởng).
- Heuristic tốt giảm mạnh số nút tìm kiếm, nhưng chi phí tiền xử lý phải được tính vào.
- Alpha-Beta tiết kiệm tính toán mà không đổi quyết định của Minimax.
- Biểu diễn bằng đặc trưng giúp Q-Learning chơi được bản đồ mà bảng Q không xử lý nổi.

### 4.2. Hướng phát triển

1. Bổ sung đặc trưng cho Approximate Q-Learning (khoảng cách tới ma ở tầm 2–3 bước, `scaredTimer`, capsule, ngõ cụt), sau đó có thể thử Deep Q-Network.
2. Thêm sắp xếp nước đi, tìm sâu dần và bảng chuyển vị cho Alpha-Beta để tìm sâu hơn.
3. Chạy nhiều seed, nhiều bản đồ hơn, và đo ALT khi nhiều truy vấn dùng chung bảng khoảng cách.

---

## Tài liệu tham khảo

[1] UC Berkeley, “CS 188 Introduction to Artificial Intelligence: The Pac-Man Projects”. http://ai.berkeley.edu

[2] S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 4th ed. Pearson, 2020.

[3] A. V. Goldberg and C. Harrelson, “Computing the shortest path: A* search meets graph theory”, in Proc. SODA, 2005.

[4] C. J. C. H. Watkins and P. Dayan, “Q-learning”, Machine Learning, vol. 8, pp. 279–292, 1992.
