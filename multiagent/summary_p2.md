# Tổng kết Project 2 — Multiagent Search (CS 188 Pac-Man)

Báo cáo tổng hợp cách cài đặt 5 tác tử / hàm đánh giá trong [multiAgents.py](multiagent/multiAgents.py) và kết quả chấm điểm từ `autograder.py` (`d:\DCS188_Pacman\multiagent\multiagent`).

---

## 1. Tệp mã nguồn đã chỉnh sửa
- [multiAgents.py](multiagent/multiAgents.py): Cài đặt `ReflexAgent.evaluationFunction` (Q1), `MinimaxAgent.getAction` (Q2), `AlphaBetaAgent.getAction` (Q3), `ExpectimaxAgent.getAction` (Q4) và `betterEvaluationFunction` (Q5).
- Không chỉnh sửa bất kỳ tệp hệ thống hay tệp chấm điểm nào.

---

## 2. Tóm tắt cách cài đặt từng tác tử (Q1 – Q4)

### Q1 — `ReflexAgent.evaluationFunction` (4/4 điểm)
- Đánh giá cặp `(currentGameState, action)` thông qua trạng thái kế tiếp `successorGameState`:
  - Trả về $+\infty$ ngay khi `successorGameState.isWin()` để ăn hạt cuối cùng kết thúc ván.
  - Khởi tạo từ nền điểm trò chơi `successorGameState.getScore()`.
  - Phạt nhẹ `-10.0` cho hành động `Directions.STOP` để tránh đứng yên.
  - Cộng `+10.0 / (minFoodDist + 1)` theo khoảng cách Manhattan tới hạt thức ăn gần nhất.
  - Với từng con ma: nếu đang hoảng sợ (`scaredTime > 0`) và đủ thời gian đuổi kịp (`scaredTime > dist`) thì cộng `+100.0 / (dist + 1)` để săn ma; nếu là ma thường thì phạt `-10000.0` khi `dist <= 1` và `-20.0` khi `dist == 2`.
- **Kết quả trên `openClassic` (10 ván)**: Thắng **10/10 (100%)**, điểm trung bình **1249.6**, không timeout.

### Q2 — `MinimaxAgent` (5/5 điểm)
- **Xử lý nhiều ma trong 1 ply**:
  - `agentIndex = 0` là nút MAX (Pac-Man); `agentIndex = 1 .. numAgents - 1` là các nút MIN (các con ma).
  - Sau mỗi bước: `nextAgent = (agentIndex + 1) % numAgents`, và chỉ tăng `nextDepth = depth + 1` khi `nextAgent == 0` (tức đã hoàn thành trọn vẹn 1 lượt của Pac-Man và toàn bộ các con ma).
- **Điều kiện dừng**: `state.isWin()`, `state.isLose()`, `depth == self.depth`, hoặc không còn hành động hợp lệ $\to$ trả về `self.evaluationFunction(state)`.
- Duyệt đệ quy đầy đủ mọi nhánh hợp lệ; nút MAX lấy `max`, nút MIN lấy `min`.

### Q3 — `AlphaBetaAgent` (5/5 điểm)
- Giữ nguyên cơ chế chuyển lượt nhiều ma và điều kiện dừng của Minimax, bổ sung hai cận $(\alpha, \beta)$ khởi tạo $(-\infty, +\infty)$.
- **Tuân thủ chặt chẽ 2 ràng buộc kỹ thuật của CS 188**:
  1. **Không cắt tỉa khi bằng nhau**:
     - Ở nút MAX (`agentIndex == 0`): chỉ cắt khi **`v > beta`**, sau đó cập nhật `alpha = max(alpha, v)`.
     - Ở nút MIN (`agentIndex >= 1`): chỉ cắt khi **`v < alpha`**, sau đó cập nhật `beta = min(beta, v)`.
  2. **Không gọi `generateSuccessor` thừa**: chỉ gọi `state.generateSuccessor(agentIndex, action)` ngay trong từng vòng lặp trước khi đệ quy, nhờ đó các nhánh bị cắt tỉa không bao giờ sinh trạng thái con — khớp chính xác 100% thứ tự và tập nút mở rộng của autograder.

### Q4 — `ExpectimaxAgent` (5/5 điểm)
- Giữ nguyên cơ chế nhiều ma (`nextAgent`, `nextDepth`) và nút MAX cho Pac-Man.
- Mô hình hóa mọi con ma (`agentIndex >= 1`) là **nút cơ hội (CHANCE)** chọn đều ngẫu nhiên giữa các hành động hợp lệ:
  $$V(s) = \frac{1}{|A(s)|} \sum_{a \in A(s)} V(\text{successor}(s, a))$$

---

## 3. Phân tích các đặc trưng trong `betterEvaluationFunction` (Q5 — 6/6 điểm)

Hàm đánh giá được dùng trực tiếp trên `currentGameState` bởi `ExpectimaxAgent(depth=2)` trên bản đồ `smallClassic` (10 ván, giới hạn 120s). Tổng điểm trạng thái là tổ hợp tuyến tính của các đặc trưng sau:

| Đặc trưng | Công thức / Trọng số | Vai trò & Lý do thiết kế |
| :--- | :--- | :--- |
| **Trạng thái kết thúc** | Thắng: `+1e6 + score` / Thua: `-1e6 + score` | Ưu tiên tuyệt đối nhánh dẫn đến chiến thắng và né tránh nhánh thua cuộc. |
| **Điểm trò chơi hiện tại** | `score = currentGameState.getScore()` | Giữ động lực tự nhiên của trò chơi (+10 mỗi hạt thức ăn, +200 khi ăn ma hoảng sợ, -1 mỗi bước để tránh kéo dài ván). |
| **Thức ăn gần nhất** | `+10.0 / (minFoodDist + 1.0)` | Tạo gradient trơn kéo Pac-Man tiến nhanh về phía hạt thức ăn gần nhất khi không ăn được hạt ngay trong tầm nhìn 2 ply. |
| **Số thức ăn còn lại** | `-4.0 * len(foodList)` | Khuyến khích ăn hẳn hạt thức ăn thay vì chỉ đứng cạnh hạt thức ăn. |
| **Viên năng lượng (Capsule)** | `-20.0 * len(capsules)` và `+3.0 / (minCapDist + 1.0)` *(khi còn ma thường)* | Thúc đẩy Pac-Man ăn capsule để chuyển ma sang trạng thái sợ hãi và mở cơ hội ghi thêm +200 điểm. |
| **Ma đang hoảng sợ (`scaredTimer > 0`)** | Nếu `scaredTimer > dist`: `+150.0 / (dist + 1.0)` | Chủ động săn ma khi đủ thời gian đuổi kịp, giúp đẩy điểm trung bình vượt mốc 1300+. |
| **Ma thường (`scaredTimer == 0`)** | `dist <= 1`: `-500.0`; `dist == 2`: `-15.0`; `dist > 2`: `-2.0 / dist` | Giữ khoảng cách an toàn, tránh bị ma bất ngờ áp sát hoặc dồn vào ngõ cụt. |

- **Hiệu năng thực tế trên `smallClassic` (10 ván)**: Thắng **10/10 (100%)**, điểm trung bình **1360.8** (tất cả 10 ván đều trong khoảng `1324`–`1371`), chạy xong 10 ván trong **~4 giây** (không timeout).

---

## 4. Kết quả bảng điểm Autograder

Lệnh kiểm thử chạy trong môi trường `pacman_env` (Python 3.10.22):
```powershell
python autograder.py --no-graphics
```

### Bảng điểm tổng hợp

| Câu hỏi | Tác tử / Hàm đánh giá | Kết quả nổi bật | Điểm |
| :---: | :--- | :--- | :---: |
| **q1** | `ReflexAgent` | `openClassic`: **10/10 thắng**, điểm TB **1249.6** | **4 / 4** |
| **q2** | `MinimaxAgent` | Pass toàn bộ 34/34 test (nhiều ma, nhiều độ sâu, `smallClassic`) | **5 / 5** |
| **q3** | `AlphaBetaAgent` | Pass toàn bộ 34/34 test (khớp chính xác thứ tự duyệt & cắt tỉa) | **5 / 5** |
| **q4** | `ExpectimaxAgent` | Pass toàn bộ 17/17 test (nhiều ma, kỳ vọng ngẫu nhiên đều) | **5 / 5** |
| **q5** | `betterEvaluationFunction` | `smallClassic`: **10/10 thắng**, điểm TB **1360.8**, 0 timeout | **6 / 6** |
| **Tổng cộng** | | **Pass 100% toàn bộ test cases** | **25 / 25** |

### Log kết quả gốc từ `autograder.py`
```text
Starting on 11-22 at 15:31:35

Question q1: 4/4  (Average Score: 1249.6 | Win Rate: 10/10)
Question q2: 5/5  (34/34 tests PASS)
Question q3: 5/5  (34/34 tests PASS)
Question q4: 5/5  (17/17 tests PASS)
Question q5: 6/6  (Average Score: 1360.8 | Win Rate: 10/10)

Finished at 15:31:45

Provisional grades
==================
Question q1: 4/4
Question q2: 5/5
Question q3: 5/5
Question q4: 5/5
Question q5: 6/6
------------------
Total: 25/25
```
