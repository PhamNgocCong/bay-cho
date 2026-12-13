"""
run_experiments.py
------------------
Script thực nghiệm tự động (chế độ không đồ họa -q) so sánh 3 nhóm kỹ thuật AI CS 188:
1. Nhóm Search (P1)     : DFS, BFS, UCS, A* (Manhattan), A* (ALT Landmark) trên large_25x25 & xlarge_35x35.
2. Nhóm Multiagent (P2) : Reflex, Minimax, Alpha-Beta Pruning (depth 2, 3), Expectimax trên bản đồ nhiều ma
                          (complex_ghosts_30x30 với 4 ma / 2 ma và smallClassic để đo Win Rate toàn ván).
3. Nhóm RL (P3)         : Tốc độ hội tụ theo số episode giữa Tabular Q-Learning và Approximate Q-Learning
                          trên smallGrid và complex_ghosts_30x30.

Thu thập đầy đủ 6 độ đo cho mỗi cấu hình (trung bình qua nhiều lần lặp):
- Average Score
- Win Rate (%)
- Path Length/Steps
- Nodes Expanded
- Execution Time (s)      [time.perf_counter]
- Peak Memory (MB)        [tracemalloc]

Xuất kết quả ra CSV trong extension_benchmark/results/.
Sử dụng chế độ --worker (search|multiagent|rl) qua subprocess để cô lập hoàn toàn sys.path giữa P1/P2/P3.
"""

import argparse
from collections import deque
import csv
from pathlib import Path
import random
import subprocess
import sys
import time
import tracemalloc


BASE_DIR = Path(__file__).resolve().parent
LAYOUTS_DIR = BASE_DIR / "layouts"
RESULTS_DIR = BASE_DIR / "results"
PROJECT_ROOT = BASE_DIR.parent

SEARCH_DIR = PROJECT_ROOT / "search" / "search"
MULTIAGENT_DIR = PROJECT_ROOT / "multiagent" / "multiagent"
RL_DIR = PROJECT_ROOT / "reinforcement" / "reinforcement"

CSV_FIELDS = [
    "Group",
    "Scenario",
    "Layout",
    "Algorithm",
    "Detail",
    "Episodes",
    "Runs",
    "Average Score",
    "Win Rate (%)",
    "Path Length/Steps",
    "Nodes Expanded",
    "Execution Time (s)",
    "Peak Memory (MB)",
    "Score Std",
]


def write_csv(filepath: Path, rows):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ============================================================================
# WORKER 1: NHÓM SEARCH (PROJECT 1)
# ============================================================================
def _build_alt_landmark_heuristic(walls, goal):
    """
    Xây dựng hàm heuristic ALT (A*, Landmarks, Triangle inequality) dựa trên 4 điểm mốc gần 4 góc mê cung.
    Với mọi nút s: h_ALT(s) = max(Manhattan(s, goal), max_{l in L} |d_maze(l, goal) - d_maze(l, s)|).
    Theo bất đẳng thức tam giác, h_ALT luôn 100% admissible và consistent nhưng vượt tường/ngõ cụt tốt hơn Manhattan.
    """
    w, h = walls.width, walls.height
    open_cells = [(x, y) for x in range(1, w - 1) for y in range(1, h - 1) if not walls[x][y]]
    corner_targets = [(1, 1), (1, h - 2), (w - 2, 1), (w - 2, h - 2)]
    landmarks = []
    for tx, ty in corner_targets:
        nearest = min(open_cells, key=lambda p: abs(p[0] - tx) + abs(p[1] - ty))
        if nearest not in landmarks:
            landmarks.append(nearest)

    landmark_dists = []
    for lm in landmarks:
        dist_map = {lm: 0}
        q = deque([lm])
        while q:
            cx, cy = q.popleft()
            cd = dist_map[(cx, cy)]
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if not walls[nx][ny] and (nx, ny) not in dist_map:
                    dist_map[(nx, ny)] = cd + 1
                    q.append((nx, ny))
        if goal in dist_map:
            landmark_dists.append((dist_map, dist_map[goal]))

    def alt_heuristic(pos, problem=None):
        h_val = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        for dmap, d_goal in landmark_dists:
            d_pos = dmap.get(pos)
            if d_pos is not None:
                diff = abs(d_goal - d_pos)
                if diff > h_val:
                    h_val = diff
        return h_val

    return alt_heuristic


def run_search_worker():
    sys.path.insert(0, str(SEARCH_DIR))
    import layout as pac_layout
    import pacman
    import search
    import searchAgents

    layouts = [
        ("large_25x25", LAYOUTS_DIR / "large_25x25.lay"),
        ("xlarge_35x35", LAYOUTS_DIR / "xlarge_35x35.lay"),
    ]
    num_runs = 20
    rows = []

    for layout_name, layout_path in layouts:
        lay = pac_layout.getLayout(str(layout_path))
        assert lay is not None, f"Không nạp được {layout_path}"
        gs = pacman.GameState()
        gs.initialize(lay, 0)
        goal = (1, 1)

        # Tạo trước ALT heuristic trên cùng bản đồ (đo riêng cả thời gian tiền xử lý lẫn tìm kiếm)
        t_pre0 = time.perf_counter()
        alt_h = _build_alt_landmark_heuristic(lay.walls, goal)
        precompute_time = time.perf_counter() - t_pre0

        algo_specs = [
            ("DFS", lambda p: search.depthFirstSearch(p), "Graph Search (Stack)", 0.0),
            ("BFS", lambda p: search.breadthFirstSearch(p), "Graph Search (Queue)", 0.0),
            ("UCS", lambda p: search.uniformCostSearch(p), "PriorityQueue g(n)", 0.0),
            (
                "A* (Manhattan)",
                lambda p: search.aStarSearch(p, searchAgents.manhattanHeuristic),
                "f(n)=g(n)+Manhattan",
                0.0,
            ),
            (
                "A* (ALT Landmark)",
                # preprocessing is part of the cost of answering one query
                lambda p, w=lay.walls: search.aStarSearch(p, _build_alt_landmark_heuristic(w, goal)),
                f"f(n)=g(n)+ALT(4 landmarks, pre={precompute_time*1000:.1f}ms)",
                0.0,
            ),
        ]

        for algo_name, solver_fn, detail, _ in algo_specs:
            scores, wins, lengths, expanded_list, times, mems = [], [], [], [], [], []
            for _ in range(num_runs):
                prob = searchAgents.PositionSearchProblem(
                    gs, goal=goal, warn=False, visualize=False
                )
                t0 = time.perf_counter()
                actions = solver_fn(prob)
                elapsed = time.perf_counter() - t0
                tracemalloc.start()  # separate pass: tracing slows the timed code
                solver_fn(searchAgents.PositionSearchProblem(gs, goal=goal, warn=False, visualize=False))
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                cost = prob.getCostOfActions(actions)
                reached = (cost < 999999) and (len(actions) > 0)
                # Điểm chuẩn bài toán tìm đường đơn mục tiêu Pac-Man: +500 thắng +10 ăn đích -1/bước
                score = (510 - len(actions)) if reached else -500
                scores.append(score)
                wins.append(100.0 if reached else 0.0)
                lengths.append(len(actions))
                expanded_list.append(prob._expanded)
                times.append(elapsed)
                mems.append(peak_bytes / (1024.0 * 1024.0))

            row = {
                "Group": "Search",
                "Scenario": "Single-Goal Maze Navigation",
                "Layout": layout_name,
                "Algorithm": algo_name,
                "Detail": detail,
                "Episodes": 0,
                "Runs": num_runs,
                "Average Score": round(sum(scores) / num_runs, 2),
                "Win Rate (%)": round(sum(wins) / num_runs, 2),
                "Path Length/Steps": round(sum(lengths) / num_runs, 2),
                "Nodes Expanded": round(sum(expanded_list) / num_runs, 2),
                "Execution Time (s)": round(sum(times) / num_runs, 6),
                "Peak Memory (MB)": round(sum(mems) / num_runs, 4),
            }
            rows.append(row)
            print(
                f"  [Search] {layout_name:12s} | {algo_name:18s} | len={row['Path Length/Steps']:6.1f} "
                f"| nodes={row['Nodes Expanded']:6.1f} | time={row['Execution Time (s)']:.5f}s "
                f"| mem={row['Peak Memory (MB)']:.3f}MB",
                flush=True,
            )

    out_path = RESULTS_DIR / "search_benchmark.csv"
    write_csv(out_path, rows)
    print(f"[Search] Đã lưu {out_path}", flush=True)


# ============================================================================
# WORKER 2: NHÓM MULTIAGENT (PROJECT 2)
# ============================================================================
def run_multiagent_worker():
    sys.path.insert(0, str(MULTIAGENT_DIR))
    import ghostAgents
    import layout as pac_layout
    import multiAgents
    import pacman

    # Bọc GameState.generateSuccessor để đếm chính xác số nút sinh ra trong cây tìm kiếm
    orig_gen_succ = pacman.GameState.generateSuccessor
    counter = {"nodes": 0}

    def counting_gen_succ(self, agentIndex, action):
        counter["nodes"] += 1
        successor = orig_gen_succ(self, agentIndex, action)
        pacman.GameState.explored.clear()  # autograder bookkeeping, would swamp the memory figure
        return successor

    pacman.GameState.generateSuccessor = counting_gen_succ

    def simulate_game(lay, num_ghosts, agent_factory, max_steps, seed, trace=False):
        random.seed(seed)
        pacman.GameState.explored.clear()
        gs = pacman.GameState()
        gs.initialize(lay, num_ghosts)
        pac = agent_factory()
        ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(num_ghosts)]

        counter["nodes"] = 0
        if trace:
            tracemalloc.start()
        t0 = time.perf_counter()

        steps = 0
        actions = []
        while not gs.isWin() and not gs.isLose() and steps < max_steps:
            action = pac.getAction(gs)
            if action is None:
                break
            actions.append(action)
            gs = orig_gen_succ(gs, 0, action)
            steps += 1
            if gs.isWin() or gs.isLose():
                break
            for idx, ghost in enumerate(ghosts, start=1):
                g_act = ghost.getAction(gs)
                gs = orig_gen_succ(gs, idx, g_act)
                if gs.isWin() or gs.isLose():
                    break

        elapsed = time.perf_counter() - t0
        peak_bytes = 0
        if trace:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        return {
            "actions": actions,
            "score": gs.getScore(),
            "win": 100.0 if gs.isWin() else 0.0,
            "steps": steps,
            "nodes": counter["nodes"],
            "time": elapsed,
            "mem": peak_bytes / (1024.0 * 1024.0),
        }

    lay_30 = pac_layout.getLayout(str(LAYOUTS_DIR / "complex_ghosts_30x30.lay"))
    lay_small = pac_layout.getLayout(str(MULTIAGENT_DIR / "layouts" / "smallClassic.lay"))
    assert lay_30 is not None and lay_small is not None

    # Cấu hình gồm 2 kịch bản bổ trợ nhau:
    # (1) complex_ghosts_30x30 (nhiều ma): đo chính xác Nodes Expanded, Time, Score, Memory trên ma trận lớn 30x30.
    #     - Với 2 ma hoạt động (-k 2): chạy đủ cả 5 tác tử gồm Alpha-Beta depth=2 và depth=3 (3 lượt x 10 bước).
    #     - Với đủ 4 ma (-k 4): chạy Reflex, Minimax d=2, Alpha-Beta d=2, Expectimax d=2 (3 lượt x 8 bước).
    # (2) smallClassic (2 ma, toàn ván đến thắng/thua): đo Win Rate (%) thực tế cho tất cả 5 tác tử (gồm Alpha-Beta d=3).
    experiments = [
        # --- Kịch bản A: complex_ghosts_30x30 (đủ 4 ma, 4 capsules, 3 lượt x 4 bước) ---
        ("30x30 (4 Ghosts, 4-step rollout)", "complex_ghosts_30x30", lay_30, 4, 4, 3, "Reflex", lambda: multiAgents.ReflexAgent()),
        ("30x30 (4 Ghosts, 4-step rollout)", "complex_ghosts_30x30", lay_30, 4, 4, 3, "Minimax (d=2)", lambda: multiAgents.MinimaxAgent(evalFn="better", depth="2")),
        ("30x30 (4 Ghosts, 4-step rollout)", "complex_ghosts_30x30", lay_30, 4, 4, 3, "Alpha-Beta (d=2)", lambda: multiAgents.AlphaBetaAgent(evalFn="better", depth="2")),
        ("30x30 (4 Ghosts, 4-step rollout)", "complex_ghosts_30x30", lay_30, 4, 4, 3, "Expectimax (d=2)", lambda: multiAgents.ExpectimaxAgent(evalFn="better", depth="2")),
        # --- Kịch bản B: complex_ghosts_30x30 (2 ma, so sánh đầy đủ cả Alpha-Beta d=3, 3 lượt x 6 bước) ---
        ("30x30 (2 Ghosts, 6-step rollout)", "complex_ghosts_30x30", lay_30, 2, 6, 3, "Reflex", lambda: multiAgents.ReflexAgent()),
        ("30x30 (2 Ghosts, 6-step rollout)", "complex_ghosts_30x30", lay_30, 2, 6, 3, "Minimax (d=2)", lambda: multiAgents.MinimaxAgent(evalFn="better", depth="2")),
        ("30x30 (2 Ghosts, 6-step rollout)", "complex_ghosts_30x30", lay_30, 2, 6, 3, "Alpha-Beta (d=2)", lambda: multiAgents.AlphaBetaAgent(evalFn="better", depth="2")),
        ("30x30 (2 Ghosts, 6-step rollout)", "complex_ghosts_30x30", lay_30, 2, 6, 3, "Alpha-Beta (d=3)", lambda: multiAgents.AlphaBetaAgent(evalFn="better", depth="3")),
        ("30x30 (2 Ghosts, 6-step rollout)", "complex_ghosts_30x30", lay_30, 2, 6, 3, "Expectimax (d=2)", lambda: multiAgents.ExpectimaxAgent(evalFn="better", depth="2")),
        # --- Kịch bản C: smallClassic (toàn ván đến thắng/thua với 2 ma, lặp 2 lượt công bằng cho cả 5 tác tử) ---
        ("Full Game (2 Ghosts)", "smallClassic", lay_small, 2, 250, 20, "Reflex", lambda: multiAgents.ReflexAgent()),
        ("Full Game (2 Ghosts)", "smallClassic", lay_small, 2, 250, 20, "Minimax (d=2)", lambda: multiAgents.MinimaxAgent(evalFn="better", depth="2")),
        ("Full Game (2 Ghosts)", "smallClassic", lay_small, 2, 250, 20, "Alpha-Beta (d=2)", lambda: multiAgents.AlphaBetaAgent(evalFn="better", depth="2")),
        ("Full Game (2 Ghosts)", "smallClassic", lay_small, 2, 250, 20, "Alpha-Beta (d=3)", lambda: multiAgents.AlphaBetaAgent(evalFn="better", depth="3")),
        ("Full Game (2 Ghosts)", "smallClassic", lay_small, 2, 250, 20, "Expectimax (d=2)", lambda: multiAgents.ExpectimaxAgent(evalFn="better", depth="2")),
    ]

    rows = []
    played = {}
    for scenario, layout_name, lay, n_ghosts, max_steps, n_runs, algo_name, factory in experiments:
        runs_res = [
            simulate_game(lay, n_ghosts, factory, max_steps, seed=100 + r)
            for r in range(n_runs)
        ]
        # memory pass on 2 seeds only; timings above stay untraced
        mem_res = [simulate_game(lay, n_ghosts, factory, max_steps, seed=100 + r, trace=True) for r in range(2)]
        played[(scenario, algo_name)] = [x["actions"] for x in runs_res]
        mean = sum(x["score"] for x in runs_res) / n_runs
        row = {
            "Group": "Multiagent",
            "Scenario": scenario,
            "Layout": layout_name,
            "Algorithm": algo_name,
            "Detail": f"ghosts={n_ghosts}, max_steps={max_steps}",
            "Episodes": 0,
            "Runs": n_runs,
            "Average Score": round(sum(x["score"] for x in runs_res) / n_runs, 2),
            "Win Rate (%)": round(sum(x["win"] for x in runs_res) / n_runs, 2),
            "Path Length/Steps": round(sum(x["steps"] for x in runs_res) / n_runs, 2),
            "Nodes Expanded": round(sum(x["nodes"] for x in runs_res) / n_runs, 2),
            "Execution Time (s)": round(sum(x["time"] for x in runs_res) / n_runs, 4),
            "Peak Memory (MB)": round(sum(x["mem"] for x in mem_res) / len(mem_res), 4),
            "Score Std": round((sum((x["score"] - mean) ** 2 for x in runs_res) / (n_runs - 1)) ** 0.5, 1),
        }
        rows.append(row)
        print(
            f"  [Multiagent] {scenario:34s} | {algo_name:16s} | score={row['Average Score']:7.1f} "
            f"| win={row['Win Rate (%)']:5.1f}% | nodes={row['Nodes Expanded']:8.1f} "
            f"| time={row['Execution Time (s)']:.3f}s",
            flush=True,
        )

    for (scenario, algo), acts in played.items():
        if algo == "Minimax (d=2)":
            same = acts == played[(scenario, "Alpha-Beta (d=2)")]
            print(f"  [Check] {scenario}: Minimax and Alpha-Beta action sequences identical = {same}", flush=True)

    out_path = RESULTS_DIR / "multiagent_benchmark.csv"
    write_csv(out_path, rows)
    print(f"[Multiagent] Đã lưu {out_path}", flush=True)


# ============================================================================
# WORKER 3: NHÓM REINFORCEMENT LEARNING (PROJECT 3)
# ============================================================================
def run_rl_episode(lay, num_ghosts, agent, max_steps, training: bool):
    """Play one game. The RL project directory must already be on sys.path."""
    import ghostAgents
    import pacman

    gs = pacman.GameState()
    gs.initialize(lay, num_ghosts)
    agent.registerInitialState(gs)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(num_ghosts)]

    steps = 0
    while not gs.isWin() and not gs.isLose() and steps < max_steps:
        if training:
            agent.observationFunction(gs)  # delivers the previous transition to update()
        action = agent.getAction(gs)
        if action is None:
            break
        gs = gs.generateSuccessor(0, action)
        steps += 1
        for idx, ghost in enumerate(ghosts, start=1):
            if gs.isWin() or gs.isLose():
                break
            gs = gs.generateSuccessor(idx, ghost.getAction(gs))
        pacman.GameState.explored.clear()

    if training:
        agent.final(gs)
    return gs.getScore(), (100.0 if gs.isWin() else 0.0), steps


def run_rl_worker():
    sys.path.insert(0, str(RL_DIR))
    import layout as pac_layout
    import pacman
    import qlearningAgents

    def benchmark_rl_curve(scenario, layout_name, lay, num_ghosts, checkpoints, max_train_steps, max_test_steps, test_runs=10):
        curve_rows = []
        configs = [
            (
                "Tabular Q-Learning",
                lambda: qlearningAgents.PacmanQAgent(
                    epsilon=0.05, gamma=0.8, alpha=0.2, numTraining=max(checkpoints)
                ),
            ),
            (
                "Approximate Q-Learning",
                lambda: qlearningAgents.ApproximateQAgent(
                    extractor="SimpleExtractor",
                    epsilon=0.05,
                    gamma=0.8,
                    alpha=0.2,
                    numTraining=max(checkpoints),
                ),
            ),
        ]

        for algo_name, factory, trace in [(n, f, t) for n, f in configs for t in (False, True)]:
            pacman.GameState.explored.clear()
            random.seed(42)
            agent = factory()
            orig_eps = agent.epsilon
            orig_alpha = agent.alpha

            if trace:
                tracemalloc.start()
            else:
                first_row = len(curve_rows)
            traced_row = 0
            cumulative_train_time = 0.0
            trained_so_far = 0

            for cp in checkpoints:
                delta = cp - trained_so_far
                if delta > 0:
                    agent.epsilon = orig_eps
                    agent.alpha = orig_alpha
                    t0 = time.perf_counter()
                    for _ in range(delta):
                        run_rl_episode(lay, num_ghosts, agent, max_train_steps, training=True)
                    cumulative_train_time += time.perf_counter() - t0
                    trained_so_far = cp

                if trace:  # training memory only; fill it into the timed pass's rows
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    curve_rows[first_row + traced_row]["Peak Memory (MB)"] = round(peak_bytes / (1024.0 * 1024.0), 4)
                    traced_row += 1
                    continue

                # Đánh giá trên test_runs ván (tắt exploration và learning rate)
                agent.epsilon = 0.0
                agent.alpha = 0.0
                test_scores, test_wins, test_steps = [], [], []
                train_rng = random.getstate()  # evaluation must not change training
                for r in range(test_runs):
                    random.seed(500 + r)
                    sc, wn, st = run_rl_episode(lay, num_ghosts, agent, max_test_steps, training=False)
                    test_scores.append(sc)
                    test_wins.append(wn)
                    test_steps.append(st)
                random.setstate(train_rng)

                # Số lượng mục trạng thái-hành động (Tabular) hoặc trọng số đặc trưng (Approximate) đã học
                if hasattr(agent, "weights") and isinstance(agent, qlearningAgents.ApproximateQAgent):
                    learned_entries = sum(1 for v in agent.weights.values() if v)
                else:
                    learned_entries = sum(1 for v in agent.qValues.values() if v)  # reads insert zeros

                row = {
                    "Group": "RL",
                    "Scenario": scenario,
                    "Layout": layout_name,
                    "Algorithm": algo_name,
                    "Detail": f"ghosts={num_ghosts}, test_runs={test_runs}",
                    "Episodes": cp,
                    "Runs": test_runs,
                    "Average Score": round(sum(test_scores) / test_runs, 2),
                    "Win Rate (%)": round(sum(test_wins) / test_runs, 2),
                    "Path Length/Steps": round(sum(test_steps) / test_runs, 2),
                    "Nodes Expanded": learned_entries,
                    "Execution Time (s)": round(cumulative_train_time, 4),
                    "Peak Memory (MB)": 0.0,
                    "Score Std": round((sum((x - sum(test_scores) / test_runs) ** 2 for x in test_scores) / (test_runs - 1)) ** 0.5, 1),
                }
                curve_rows.append(row)
                print(
                    f"  [RL] {layout_name:20s} | {algo_name:22s} | ep={cp:4d} "
                    f"| score={row['Average Score']:7.1f} | win={row['Win Rate (%)']:5.1f}% "
                    f"| learned={learned_entries:6d} | time={row['Execution Time (s)']:.2f}s",
                    flush=True,
                )

            if trace:
                tracemalloc.stop()
        return curve_rows

    lay_small = pac_layout.getLayout(str(RL_DIR / "layouts" / "smallGrid.lay"))
    lay_30 = pac_layout.getLayout(str(LAYOUTS_DIR / "complex_ghosts_30x30.lay"))
    assert lay_small is not None and lay_30 is not None

    rows = []
    # Kịch bản 1: smallGrid (1 ma) - thấy rõ tốc độ hội tụ đến 100% Win Rate
    rows.extend(
        benchmark_rl_curve(
            scenario="Convergence (smallGrid)",
            layout_name="smallGrid",
            lay=lay_small,
            num_ghosts=1,
            checkpoints=[0, 25, 50, 100, 200, 400, 600, 800, 1000],
            max_train_steps=150,
            max_test_steps=150,
            test_runs=100,
        )
    )
    # Kịch bản 2: complex_ghosts_30x30 (4 ma) - thấy rõ khả năng tổng quát hóa trên ma trận lớn
    rows.extend(
        benchmark_rl_curve(
            scenario="Scalability (30x30, 4 Ghosts)",
            layout_name="complex_ghosts_30x30",
            lay=lay_30,
            num_ghosts=4,
            checkpoints=[0, 10, 25, 50, 100],
            max_train_steps=80,
            max_test_steps=500,  # winning takes ~170-210 steps here
            test_runs=30,
        )
    )

    out_path = RESULTS_DIR / "rl_benchmark.csv"
    write_csv(out_path, rows)
    print(f"[RL] Đã lưu {out_path}", flush=True)


# ============================================================================
# ĐIỀU PHỐI CHÍNH (CHẠY TỪNG NHÓM TRONG SUBPROCESS CÔ LẬP)
# ============================================================================
def run_all_orchestrator():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    script_path = str(Path(__file__).resolve())

    for group_name, timeout_sec in [("search", 300), ("multiagent", 3600), ("rl", 3600)]:
        print(f"\n================ BẮT ĐẦU NHÓM: {group_name.upper()} ================", flush=True)
        res = subprocess.run(
            [sys.executable, "-u", script_path, "--worker", group_name],
            timeout=timeout_sec,
            check=True,
        )
        assert res.returncode == 0

    # Gộp tất cả các file CSV thành all_summary.csv để dễ tổng hợp báo cáo
    all_rows = []
    for fname in ["search_benchmark.csv", "multiagent_benchmark.csv", "rl_benchmark.csv"]:
        fpath = RESULTS_DIR / fname
        with fpath.open("r", encoding="utf-8") as f:
            all_rows.extend(list(csv.DictReader(f)))

    summary_path = RESULTS_DIR / "all_summary.csv"
    write_csv(summary_path, all_rows)
    print(f"\nHoàn tất toàn bộ thực nghiệm! Đã tổng hợp {len(all_rows)} dòng vào {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm benchmark CS 188 Pac-Man")
    parser.add_argument("--worker", choices=["search", "multiagent", "rl"], default=None)
    args = parser.parse_args()

    if args.worker == "search":
        run_search_worker()
    elif args.worker == "multiagent":
        run_multiagent_worker()
    elif args.worker == "rl":
        run_rl_worker()
    else:
        run_all_orchestrator()


if __name__ == "__main__":
    main()
