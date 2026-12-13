# Tổng kết Project 3 — Reinforcement Learning (CS 188 Pac-Man)

Báo cáo tổng hợp các thuật toán học tăng cường (MDP & Model-Free RL), giải thích từng bộ tham số trong `analysis.py` và lưu bảng điểm thực tế từ `autograder.py` (`d:\DCS188_Pacman\reinforcement\reinforcement`).

---

## 1. Các tệp mã nguồn đã chỉnh sửa
- [valueIterationAgents.py](reinforcement/valueIterationAgents.py): Cài đặt `ValueIterationAgent` (Q1) và `PrioritizedSweepingValueIterationAgent` (Q4 — điểm thưởng).
- [analysis.py](reinforcement/analysis.py): Thiết lập và xác minh các bộ tham số cho `question2` (Q2), `question3a`–`question3e` (Q3), và `question7` (Q7).
- [qlearningAgents.py](reinforcement/qlearningAgents.py): Cài đặt `QLearningAgent` (Q5, Q6), `PacmanQAgent` (Q8 — kế thừa) và `ApproximateQAgent` (Q9).
- Không chỉnh sửa bất kỳ tệp hệ thống hay tệp chấm điểm nào.

---

## 2. Tóm tắt các thuật toán RL đã triển khai

### 2.1. Batch Value Iteration (`ValueIterationAgent` — Q1, 5/5 điểm)
- **Nguyên lý cập nhật theo lô (Batch update)**: Ở mỗi vòng lặp $k$, tính toàn bộ $V_{k+1}(s)$ vào `newValues` dựa hoàn toàn trên $V_k$ hiện lưu trong `self.values`, rồi mới gán `self.values = newValues`.
- **Công thức Bellman**:
  $$Q_k(s, a) = \sum_{s'} T(s, a, s') \big[ R(s, a, s') + \gamma V_k(s') \big]$$
  $$V_{k+1}(s) = \begin{cases} 0 & \text{nếu } s \text{ là trạng thái kết thúc} \\ \max_{a \in A(s)} Q_k(s, a) & \text{ngược lại} \end{cases}$$
- **Trích xuất chính sách**: $\pi^*(s) = \arg\max_{a \in A(s)} Q(s, a)$ (trả về `None` nếu $s$ là trạng thái kết thúc hoặc không có hành động hợp lệ).

### 2.2. Prioritized Sweeping Value Iteration (`PrioritizedSweepingValueIterationAgent` — Q4, 1/0 điểm thưởng)
- Xây dựng tập trạng thái tiền nhiệm `predecessors[s]` gồm mọi $p$ có $T(p, a, s) > 0$.
- Đẩy tất cả trạng thái không kết thúc vào `util.PriorityQueue` với độ ưu tiên $-\text{diff} = -|V(s) - \max_a Q(s, a)|$ để ưu tiên cập nhật những trạng thái có sai số Bellman lớn nhất trước.
- Ở mỗi vòng lặp (tối đa `self.iterations`): pop trạng thái $s$, cập nhật trực tiếp $V(s) \leftarrow \max_a Q(s, a)$, rồi lan truyền ngược tới các tiền nhiệm $p \in \text{predecessors}[s]$ và gọi `pq.update(p, -diff)` nếu $\text{diff} > \theta$.

### 2.3. Tabular Q-Learning & $\epsilon$-Greedy (`QLearningAgent`, `PacmanQAgent` — Q5, Q6, Q8: 5/5 + 2/2 + 1/1 điểm)
- Lưu bảng $Q(s, a)$ bằng `util.Counter()` (mặc định trả về `0.0` cho trạng thái/hành động chưa gặp).
- **Xử lý trạng thái kết thúc**: khi `getLegalActions(state)` rỗng, `computeValueFromQValues` trả về `0.0` và `computeActionFromQValues` / `getAction` trả về `None`.
- **Phá hòa (tie-breaking)**: chọn ngẫu nhiên bằng `random.choice` giữa các hành động cùng đạt $Q(s, a)$ lớn nhất.
- **Công thức cập nhật Q-Learning (Model-Free)**:
  $$\text{sample} = r + \gamma \max_{a'} Q(s', a')$$
  $$Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha \cdot \text{sample}$$
- **Chiến lược $\epsilon$-Greedy (`getAction`)**: dùng `util.flipCoin(self.epsilon)` — chọn ngẫu nhiên trong `legalActions` với xác suất $\epsilon$ (khám phá), ngược lại chọn hành động tối ưu (khai thác).
- **Kết quả `PacmanQAgent` trên `smallGrid` (Q8)**: Sau 2000 ván huấn luyện, đạt **100/100 ván thắng (100%)** trong tập kiểm thử (ngưỡng yêu cầu $\ge 70$), điểm trung bình **500.68**.

### 2.4. Approximate Q-Learning (`ApproximateQAgent` — Q9, 4/4 điểm)
- Biểu diễn hàm giá trị hành động bằng tổ hợp tuyến tính của vector đặc trưng $f(s, a)$ và vector trọng số $w$:
  $$Q(s, a) = \sum_{i} w_i \cdot f_i(s, a)$$
- Cập nhật trọng số theo sai số TD (`difference`):
  $$\text{difference} = \big(r + \gamma \max_{a'} Q(s', a')\big) - Q(s, a)$$
  $$w_i \leftarrow w_i + \alpha \cdot \text{difference} \cdot f_i(s, a)$$

---

## 3. Giải thích từng bộ tham số trong `analysis.py`

| Hàm | Kịch bản Gridworld | Tham số đã chọn | Giải thích ngắn gọn |
| :--- | :--- | :--- | :--- |
| **`question2`** *(Q2)* | `bridgeGrid` — chỉ đổi 1 tham số để agent dám đi qua cầu đến `+10` | `discount = 0.9`<br>`noise = 0.0` | Loại bỏ nhiễu trượt sang hai bên vách cầu (`-100`). Khi hành động hoàn toàn xác định (`noise = 0.0`), đi thẳng qua cầu đến `+10` luôn có lợi hơn quay về `+1`. |
| **`question3a`** *(Q3)* | `discountGrid` — chọn lối ra gần (`+1`), chấp nhận rủi ro vách đá (`-10`) | `discount = 0.2`<br>`noise = 0.0`<br>`livingReward = 0.0` | `discount = 0.2` chiết khấu mạnh phần thưởng ở xa nên `+1` (3 bước) có giá trị lớn hơn `+10` (5 bước); `noise = 0.0` loại trừ rủi ro rơi xuống `-10` nên agent đi thẳng đường dưới (`E, E, N`). |
| **`question3b`** *(Q3)* | `discountGrid` — chọn lối ra gần (`+1`), tránh vách đá (`-10`) | `discount = 0.3`<br>`noise = 0.2`<br>`livingReward = 0.0` | `discount = 0.3` vẫn ưu tiên lối ra gần `+1`, nhưng `noise = 0.2` tạo nguy cơ trượt xuống `-10` khiến agent chọn đường vòng an toàn phía trên (`N, N, N, E, E, S, S`). |
| **`question3c`** *(Q3)* | `discountGrid` — chọn lối ra xa (`+10`), chấp nhận rủi ro vách đá (`-10`) | `discount = 0.9`<br>`noise = 0.0`<br>`livingReward = 0.0` | `discount = 0.9` giữ giá trị `+10` vượt trội so với `+1`; `noise = 0.0` cho phép đi thẳng đường ngắn nhất sát vách đá (`E, E, E, E, N`). |
| **`question3d`** *(Q3)* | `discountGrid` — chọn lối ra xa (`+10`), tránh vách đá (`-10`) | `discount = 0.9`<br>`noise = 0.2`<br>`livingReward = 0.0` | `discount = 0.9` ưu tiên `+10`, còn `noise = 0.2` buộc agent đi đường vòng phía trên qua `(0,1) -> N -> ... -> (4,2)` để tránh vách đá `-10`. |
| **`question3e`** *(Q3)* | `discountGrid` — tránh cả hai lối ra lẫn vách đá (không bao giờ kết thúc) | `discount = 0.9`<br>`noise = 0.0`<br>`livingReward = 10.0` | Phần thưởng mỗi bước `+10.0` tạo tổng giá trị kỳ vọng khi ở lại mãi mãi bằng $\frac{10}{1 - 0.9} = 100 \gg 10$, nên agent không bao giờ bước vào trạng thái kết thúc. |
| **`question7`** *(Q7)* | `bridgeGrid` bằng Q-Learning trong 50 episodes | `'NOT POSSIBLE'` | Không có cặp $(\epsilon, \alpha)$ nào đảm bảo Q-Learning hội tụ chính sách vượt cầu tối ưu với xác suất $> 99\%$ trong 50 episodes: $\epsilon$ nhỏ thì khó khám phá đến cuối cầu `+10`, $\epsilon$ lớn thì rơi vực `-100` liên tục và không kịp hội tụ. |

---

## 4. Kết quả bảng điểm Autograder

Lệnh kiểm thử chạy trong môi trường `pacman_env` (Python 3.10.22):
```powershell
python autograder.py --no-graphics
```

### Bảng điểm tổng hợp

| Câu hỏi | Nội dung | Kết quả nổi bật | Điểm |
| :---: | :--- | :--- | :---: |
| **q1** | `ValueIterationAgent` | Pass 4/4 gridworld test (batch update) | **5 / 5** |
| **q2** | Bridge Crossing Analysis (`analysis.py`) | Pass `1-bridge-grid.test` | **1 / 1** |
| **q3** | Policies (`analysis.py`) | Pass 6/6 test (`3a`–`3e`) | **6 / 6** |
| **q4** | `PrioritizedSweepingValueIterationAgent` | Pass 4/4 test *(Extra Credit)* | **1 / 0** *(+1 thưởng)* |
| **q5** | `QLearningAgent` | Pass 4/4 test | **5 / 5** |
| **q6** | Epsilon-Greedy (`getAction`) | Pass 4/4 test | **2 / 2** |
| **q7** | Bridge Crossing Revisited (`analysis.py`) | Pass `grade-agent.test` (`NOT POSSIBLE`) | **1 / 1** |
| **q8** | `PacmanQAgent` | `smallGrid`: **100/100 thắng**, điểm TB **500.68** | **1 / 1** |
| **q9** | `ApproximateQAgent` | Pass 5/5 test (gồm `5-coord-extractor.test`) | **4 / 4** |
| **Tổng cộng** | | **Pass 100% toàn bộ test cases** | **26 / 25** |

### Log kết quả gốc từ `autograder.py`
```text
Provisional grades
==================
Question q1: 5/5
Question q2: 1/1
Question q3: 6/6
Question q4: 1/0
Question q5: 5/5
Question q6: 2/2
Question q7: 1/1
Question q8: 1/1
Question q9: 4/4
------------------
Total: 26/25
```
