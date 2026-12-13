# Tổng kết Project 1 — Search (CS 188 Pac-Man)

Báo cáo tổng hợp các thuật toán tìm kiếm, hàm heuristic đã thiết kế và kết quả chấm điểm từ `autograder.py` cho Project 1 (`d:\DCS188_Pacman\search\search`).

---

## 1. Các tệp mã nguồn đã chỉnh sửa
- [search.py](search/search.py): Cài đặt 4 thuật toán tìm kiếm tổng quát (`depthFirstSearch`, `breadthFirstSearch`, `uniformCostSearch`, `aStarSearch`).
- [searchAgents.py](search/searchAgents.py): Cài đặt `CornersProblem`, `cornersHeuristic`, `foodHeuristic`, `ClosestDotSearchAgent.findPathToClosestDot` và `AnyFoodSearchProblem.isGoalState`.
- Không chỉnh sửa bất kỳ tệp hệ thống hay tệp `autograder.py` nào.

---

## 2. Các thuật toán đã cài đặt

| Câu hỏi | Hàm / Lớp | Thuật toán & Cấu trúc dữ liệu | Đặc điểm chính & Kết quả tiêu biểu |
| :---: | :--- | :--- | :--- |
| **Q1** | `depthFirstSearch` | **Graph Search DFS** dùng `util.Stack` (LIFO) + `visited = set()` | Kiểm tra đích và đánh dấu `visited` khi pop, tránh vòng lặp vô hạn. Trên `mediumMaze`: độ dài nghiệm **130**, mở rộng **146** nút. |
| **Q2** | `breadthFirstSearch` | **Graph Search BFS** dùng `util.Queue` (FIFO) + `visited = set()` | Mở rộng theo tầng độ sâu, tìm nghiệm ít bước nhất khi chi phí bước bằng nhau. Trên `mediumMaze`: độ dài nghiệm **68**, mở rộng **269** nút. |
| **Q3** | `uniformCostSearch` | **Graph Search UCS (Dijkstra)** dùng `util.PriorityQueue` ưu tiên theo $g(n)$ + `visited = set()` | Kiểm tra đích khi pop (đảm bảo tối ưu cho trọng số không âm, pass `ucs_5_goalAtDequeue`). Trên `mediumMaze`: chi phí đồng nhất (68 bước, 269 nút), `StayEast` (74 bước, 260 nút), `StayWest` (152 bước, 173 nút). |
| **Q4** | `aStarSearch` | **Graph Search A\*** dùng `util.PriorityQueue` ưu tiên theo $f(n) = g(n) + h(n)$ + `visited = set()` | Kiểm tra đích khi pop (pass `astar_3_goalAtDequeue`). Trên `mediumMaze` với `manhattanHeuristic`: độ dài nghiệm **68**, mở rộng **221** nút (giảm từ 269 của BFS/UCS). |
| **Q5** | `CornersProblem` | Không gian trạng thái `(position, visitedCorners)` với `visitedCorners` là tuple 4 `bool` | Hashable để tương thích với Graph Search; `isGoalState` kiểm tra `all(visitedCorners)`; chi phí mỗi bước = 1. Trên `tinyCorner` bằng BFS: độ dài nghiệm **28**. |
| **Q8** | `ClosestDotSearchAgent` & `AnyFoodSearchProblem` | **Tìm kiếm tham lam tuần tự** dùng `search.bfs(problem)` trên `AnyFoodSearchProblem` | `AnyFoodSearchProblem.isGoalState` kiểm tra `self.food[x][y]`; BFS tìm đường ngắn nhất đến hạt thức ăn gần nhất. Trên `bigSearch`: thắng với tổng chi phí **350**, điểm **2360**. |

---

## 3. Thiết kế các hàm Heuristic

### 3.1. `cornersHeuristic` (Q6 — Bài toán đi qua 4 góc)
- **Ý tưởng**: Giải **chính xác** bài toán thư giãn (relaxed problem) khi bỏ toàn bộ tường trong mê cung (khoảng cách giữa 2 ô là khoảng cách Manhattan $d_M$).
- **Công thức**: Gọi $U$ là tập các góc chưa thăm ($|U| \le 4$). Nếu $U = \emptyset$, trả về $0$. Ngược lại, duyệt toàn bộ hoán vị của $U$ (tối đa $4! = 24$ thứ tự):
  $$h(s) = \min_{\pi \in \text{Perm}(U)} \left( d_M(\text{pos}, \pi_1) + \sum_{i=1}^{|U|-1} d_M(\pi_i, \pi_{i+1}) \right)$$
- **Chứng minh tính chất**:
  - **Admissible & Consistent**: Vì $h(s)$ là chi phí tối ưu chính xác ($h^*_{\text{relaxed}}$) của một bài toán thư giãn hợp lệ (bỏ ràng buộc tường), $h(s)$ luôn thỏa mãn $0 \le h(s) \le h^*(s)$ và bất đẳng thức tam giác $h(s) - h(s') \le 1$ với mọi bước đi hợp lệ.
- **Hiệu năng thực tế**: Trên `mediumCorners`, A* tìm ra đường đi tối ưu độ dài **106** và chỉ mở rộng **741 nút** (ngưỡng yêu cầu để đạt điểm tối đa 3/3 là $\le 1200$ nút).

### 3.2. `foodHeuristic` (Q7 — Bài toán ăn toàn bộ thức ăn)
- **Ý tưởng**: Sử dụng **khoảng cách mê cung thực tế lớn nhất** từ vị trí hiện tại `position` đến các hạt thức ăn còn lại $F$:
  $$h(p, F) = \begin{cases} 0 & \text{nếu } F = \emptyset \\ \max_{f \in F} d_{\text{maze}}(p, f) & \text{ngược lại} \end{cases}$$
- **Tối ưu tốc độ bằng bộ nhớ đệm (`problem.heuristicInfo`)**:
  - Thay vì chạy tìm đường lại cho từng cặp `(position, food)`, khi gặp một tọa độ thức ăn $f$ lần đầu, thuật toán chạy **BFS đúng 1 lần duy nhất** trên `problem.walls` từ $f$ để tính trước khoảng cách mê cung tới mọi ô đi được và lưu vào `problem.heuristicInfo['foodDist'][f]`.
  - Mọi lần gọi `foodHeuristic` tiếp theo chỉ cần tra cứu bảng băm $O(1)$ cho từng hạt thức ăn còn lại.
- **Chứng minh tính chất**:
  - **Admissible**: Để ăn hết mọi hạt thức ăn trong $F$, Pac-Man ít nhất phải di chuyển được tới hạt có khoảng cách mê cung xa nhất.
  - **Consistent**: Với mọi bước di chuyển hợp lệ $p \to p'$ (tập thức ăn mới là $F' \subseteq F$), giả sử $f^* = \arg\max_{f \in F} d_{\text{maze}}(p, f)$:
    - Nếu $p' = f^*$ (bước đi ăn đúng hạt xa nhất): $d_{\text{maze}}(p, f^*) = 1$ và $h(p', F') \ge 0 \implies h(p, F) - h(p', F') \le 1$.
    - Nếu $p' \ne f^*$: $f^* \in F' \implies h(p', F') \ge d_{\text{maze}}(p', f^*) \ge d_{\text{maze}}(p, f^*) - 1 = h(p, F) - 1 \implies h(p, F) - h(p', F') \le 1$.
- **Hiệu năng thực tế**: Vượt qua 17/17 bài kiểm tra admissibility & consistency; trên `trickySearch`, A* chỉ mở rộng **4137 nút** (dưới xa ngưỡng khắt khe nhất là `7000`, đạt **5/4 điểm** bao gồm điểm thưởng).

---

## 4. Kết quả bảng điểm Autograder

Lệnh kiểm thử chạy trong môi trường `pacman_env` (Python 3.10.22):
```powershell
python autograder.py --no-graphics
```

### Bảng điểm tổng hợp

| Câu hỏi | Nội dung | Chỉ số nổi bật | Điểm đạt được |
| :---: | :--- | :--- | :---: |
| **q1** | Depth-First Search | `mediumMaze`: 130 bước, 146 nút | **3 / 3** |
| **q2** | Breadth-First Search | `mediumMaze`: 68 bước, 269 nút | **3 / 3** |
| **q3** | Uniform Cost Search | Pass 10/10 test (kể cả `goalAtDequeue`) | **3 / 3** |
| **q4** | A* Search | `mediumMaze`: 68 bước, 221 nút | **3 / 3** |
| **q5** | Finding All the Corners | `tinyCorner`: 28 bước | **3 / 3** |
| **q6** | Corners Heuristic | `mediumCorners`: 106 bước, **741 nút** ($\le 1200$) | **3 / 3** |
| **q7** | Eating All The Dots | `trickySearch`: **4137 nút** ($\le 7000$), pass 17/17 sanity test | **5 / 4** *(+1 thưởng)* |
| **q8** | Suboptimal Search | Pass 13/13 `closest_dot` test | **3 / 3** |
| **Tổng cộng** | | **Pass 100% toàn bộ test cases** | **26 / 25** |

### Kết quả gốc từ `autograder.py`
```text
Provisional grades
==================
Question q1: 3/3 
Question q2: 3/3 
Question q3: 3/3 
Question q4: 3/3 
Question q5: 3/3 
Question q6: 3/3 
Question q7: 5/4 
Question q8: 3/3 
------------------
Total: 26/25
```
