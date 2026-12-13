"""
map_generator.py
----------------
Tự động sinh 3 bản đồ Pac-Man (.lay) kích thước lớn phục vụ thực nghiệm mở rộng:
1. large_25x25.lay            : Mê cung 25x25 nhiều hành lang cụt, thức ăn phân bố theo cụm.
2. xlarge_35x35.lay           : Mê cung 35x35 nhiều hành lang cụt, thức ăn phân bố theo cụm.
3. complex_ghosts_30x30.lay   : Mê cung 30x30 có đúng 4 con ma (G) và 4 viên năng lượng (o).

Sau khi sinh, script tự kiểm tra tính liên thông (BFS), nạp trực tiếp qua layout.getLayout(...)
và chạy thử nhanh với engine pacman.py (có giới hạn timeout=15s) để đảm bảo không lỗi cú pháp.
"""

from collections import deque
from pathlib import Path
import random
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parent
LAYOUTS_DIR = BASE_DIR / "layouts"
PROJECT_ROOT = BASE_DIR.parent
SEARCH_DIR = PROJECT_ROOT / "search" / "search"
MULTIAGENT_DIR = PROJECT_ROOT / "multiagent" / "multiagent"


def _bfs_reachable(grid, start):
    """Trả về tập các ô đi được (không phải tường '%') liên thông từ vị trí start (row, col)."""
    height = len(grid)
    width = len(grid[0])
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and grid[nr][nc] != "%" and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))
    return visited


def _carve_maze_grid(width: int, height: int, loop_ratio: float, seed: int):
    """
    Sinh mê cung kích thước (width x height) với viền kín '%' bằng Randomized DFS
    (tạo nhiều hành lang cụt tự nhiên), sau đó mở thêm một tỷ lệ tường nội bộ (loop_ratio)
    để tạo các nhánh vòng lặp. Có giới hạn max_attempts để tuyệt đối không lặp vô hạn.
    """
    rng = random.Random(seed)
    grid = [["%" for _ in range(width)] for _ in range(height)]

    start_r, start_c = 1, 1
    grid[start_r][start_c] = " "
    stack = [(start_r, start_c)]
    max_attempts = width * height * 4
    steps = 0

    while stack and steps < max_attempts:
        steps += 1
        r, c = stack[-1]
        neighbors = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 1 <= nr <= height - 2 and 1 <= nc <= width - 2 and grid[nr][nc] == "%":
                neighbors.append((nr, nc, r + dr // 2, c + dc // 2))
        if neighbors:
            nr, nc, wr, wc = rng.choice(neighbors)
            grid[wr][wc] = " "
            grid[nr][nc] = " "
            stack.append((nr, nc))
        else:
            stack.pop()

    # Đục thêm một số tường nội bộ theo loop_ratio để tạo nhiều đường đi/vòng lặp
    candidate_walls = []
    for r in range(1, height - 1):
        for c in range(1, width - 1):
            if grid[r][c] == "%":
                horiz = grid[r][c - 1] == " " and grid[r][c + 1] == " "
                vert = grid[r - 1][c] == " " and grid[r + 1][c] == " "
                if horiz or vert:
                    candidate_walls.append((r, c))

    rng.shuffle(candidate_walls)
    num_open = int(len(candidate_walls) * loop_ratio)
    for r, c in candidate_walls[:num_open]:
        grid[r][c] = " "

    # Với kích thước chẵn (ví dụ 30x30), mở thêm một số lối nối ở hàng/cột áp chót
    if width % 2 == 0:
        for r in range(1, height - 1):
            if grid[r][width - 3] == " " and rng.random() < max(0.35, loop_ratio):
                grid[r][width - 2] = " "
    if height % 2 == 0:
        for c in range(1, width - 1):
            if grid[height - 3][c] == " " and rng.random() < max(0.35, loop_ratio):
                grid[height - 2][c] = " "

    return grid, rng


def _place_clustered_food(grid, reachable, forbidden, centers, dots_per_cluster, rng):
    """Đặt thức ăn '.' theo từng cụm xoay quanh các tâm (centers) trên các ô liên thông."""
    placed = set()
    for cr, cc in centers:
        candidates = [
            pos for pos in reachable
            if pos not in forbidden and pos not in placed
        ]
        candidates.sort(key=lambda p: (abs(p[0] - cr) + abs(p[1] - cc), rng.random()))
        for pos in candidates[:dots_per_cluster]:
            r, c = pos
            grid[r][c] = "."
            placed.add(pos)
    return placed


def generate_search_maze(width: int, height: int, seed: int, num_clusters: int, dots_per_cluster: int):
    """
    Sinh bản đồ tìm kiếm kích thước lớn nhiều hành lang cụt, phân bố thức ăn theo cụm.
    Đặt Pac-Man ở góc trên-phải và đảm bảo ô đích (x=1, y=1) (row=height-2, col=1)
    có thức ăn để tương thích với PositionSearchProblem của Project 1.
    """
    grid, rng = _carve_maze_grid(width, height, loop_ratio=0.12, seed=seed)

    goal_rc = (height - 2, 1)
    pac_rc = (1, width - 2)
    grid[goal_rc[0]][goal_rc[1]] = " "
    grid[pac_rc[0]][pac_rc[1]] = " "
    reachable = _bfs_reachable(grid, pac_rc)

    if goal_rc not in reachable:
        grid[1][width - 3] = " "
        grid[height - 2][2] = " "
        reachable = _bfs_reachable(grid, pac_rc)

    grid[pac_rc[0]][pac_rc[1]] = "P"
    grid[goal_rc[0]][goal_rc[1]] = "."

    cluster_templates = [
        (height // 4, width // 4),
        (height // 2, width // 2),
        (3 * height // 4, 3 * width // 4),
        (height // 4, 3 * width // 4),
        (3 * height // 4, width // 4),
    ]
    _place_clustered_food(
        grid=grid,
        reachable=reachable,
        forbidden={pac_rc, goal_rc},
        centers=cluster_templates[:num_clusters],
        dots_per_cluster=dots_per_cluster,
        rng=rng,
    )
    return grid


def generate_complex_ghosts_maze(width: int = 30, height: int = 30, seed: int = 2026):
    """
    Sinh bản đồ phức tạp 30x30 có đúng 4 con ma (G), 4 viên năng lượng (o) ở gần 4 góc
    và thức ăn phân bố theo cụm trong mê cung có nhiều vòng lặp.
    """
    grid, rng = _carve_maze_grid(width, height, loop_ratio=0.38, seed=seed)

    pac_candidates = [
        (r, c)
        for r in range(height - 5, height - 1)
        for c in range(width // 2 - 3, width // 2 + 4)
        if grid[r][c] == " "
    ]
    pac_rc = pac_candidates[len(pac_candidates) // 2]
    reachable = _bfs_reachable(grid, pac_rc)

    corner_targets = [
        (1, 1),
        (1, width - 2),
        (height - 2, 1),
        (height - 2, width - 2),
    ]
    forbidden = {pac_rc}
    capsules = []
    for tr, tc in corner_targets:
        best = min(
            (pos for pos in reachable if pos not in forbidden),
            key=lambda p: abs(p[0] - tr) + abs(p[1] - tc),
        )
        capsules.append(best)
        forbidden.add(best)

    ghost_targets = [
        (height // 4, width // 4),
        (height // 4, 3 * width // 4),
        (height // 2, width // 2 - 3),
        (height // 2, width // 2 + 3),
    ]
    ghosts = []
    for tr, tc in ghost_targets:
        far_cells = [
            pos for pos in reachable
            if pos not in forbidden
            and abs(pos[0] - pac_rc[0]) + abs(pos[1] - pac_rc[1]) >= 10
        ]
        pool = far_cells if far_cells else [pos for pos in reachable if pos not in forbidden]
        best = min(pool, key=lambda p: abs(p[0] - tr) + abs(p[1] - tc))
        ghosts.append(best)
        forbidden.add(best)

    grid[pac_rc[0]][pac_rc[1]] = "P"
    for r, c in capsules:
        grid[r][c] = "o"
    for r, c in ghosts:
        grid[r][c] = "G"

    food_centers = [
        (height // 5, width // 2),
        (height // 3, width // 5),
        (height // 3, 4 * width // 5),
        (2 * height // 3, width // 4),
        (2 * height // 3, 3 * width // 4),
        (4 * height // 5, width // 2),
    ]
    _place_clustered_food(
        grid=grid,
        reachable=reachable,
        forbidden=forbidden,
        centers=food_centers,
        dots_per_cluster=10,
        rng=rng,
    )
    return grid


def save_layout(grid, filepath: Path):
    """Lưu ma trận ký tự thành tệp .lay."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    lines = ["".join(row) for row in grid]
    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_layout(filepath: Path, expected_w: int, expected_h: int, expected_ghosts: int, expected_capsules: int):
    """
    Kiểm tra cú pháp, kích thước, viền kín, tính liên thông và xác minh nạp trực tiếp
    qua layout.getLayout(...) + chạy thử ngắn với engine pacman.py (timeout=15s).
    """
    print(f"  -> Đang kiểm tra {filepath.name} ...", flush=True)
    lines = [line.rstrip("\r\n") for line in filepath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == expected_h, f"{filepath.name}: sai chiều cao ({len(lines)} != {expected_h})"
    assert all(len(row) == expected_w for row in lines), f"{filepath.name}: chiều rộng không đồng nhất"

    assert all(ch == "%" for ch in lines[0]) and all(ch == "%" for ch in lines[-1]), f"{filepath.name}: viền trên/dưới không kín"
    assert all(row[0] == "%" and row[-1] == "%" for row in lines), f"{filepath.name}: viền trái/phải không kín"

    text = "".join(lines)
    num_p = text.count("P")
    num_g = text.count("G")
    num_o = text.count("o")
    num_food = text.count(".")
    assert num_p == 1, f"{filepath.name}: phải có đúng 1 Pac-Man (tìm thấy {num_p})"
    assert num_g == expected_ghosts, f"{filepath.name}: phải có {expected_ghosts} ma (tìm thấy {num_g})"
    assert num_o == expected_capsules, f"{filepath.name}: phải có {expected_capsules} capsule (tìm thấy {num_o})"
    assert num_food > 0, f"{filepath.name}: không có thức ăn"

    grid = [list(row) for row in lines]
    pac_rc = next((r, c) for r in range(expected_h) for c in range(expected_w) if grid[r][c] == "P")
    reachable = _bfs_reachable(grid, pac_rc)
    for r in range(expected_h):
        for c in range(expected_w):
            if grid[r][c] in (".", "o", "G"):
                assert (r, c) in reachable, f"{filepath.name}: vật thể '{grid[r][c]}' tại {(r, c)} không liên thông với P"

    # Bước 1: Kiểm tra engine nạp bản đồ qua layout.getLayout & khởi tạo GameState
    engine_dir = MULTIAGENT_DIR if expected_ghosts > 0 else SEARCH_DIR
    check_code = (
        "import layout, pacman; "
        f"lay = layout.getLayout(r'{filepath}'); "
        "assert lay is not None, 'getLayout returned None'; "
        "gs = pacman.GameState(); gs.initialize(lay, lay.getNumGhosts()); "
        "assert len(gs.getLegalActions(0)) > 0, 'No legal actions for Pacman'; "
        "print(f'ENGINE_OK {lay.width}x{lay.height} ghosts={lay.getNumGhosts()} capsules={len(lay.capsules)} food={lay.totalFood}')"
    )
    res = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    # Bước 2: Với bản đồ Search (0 ma), chạy thử ClosestDotSearchAgent ăn toàn bộ cụm thức ăn với pacman.py -q
    if expected_ghosts == 0:
        cmd = [
            sys.executable,
            "pacman.py",
            "-l", str(filepath),
            "-q",
            "-n", "1",
            "--frameTime", "0",
            "-p", "ClosestDotSearchAgent",
        ]
        run_res = subprocess.run(
            cmd,
            cwd=str(SEARCH_DIR),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        win_line = next((l.strip() for l in run_res.stdout.splitlines() if "Score:" in l or "Path found" in l), "OK")
        print(f"  [OK] {filepath.name} | {res.stdout.strip()} | pacman.py -q: {win_line}", flush=True)
    else:
        # Với bản đồ 4 ma, chạy thử 15 bước thực tế với ReflexAgent trong engine pacman để xác nhận bước đi hợp lệ
        step_check = (
            "import layout, pacman, multiAgents, ghostAgents; "
            f"lay = layout.getLayout(r'{filepath}'); "
            "gs = pacman.GameState(); gs.initialize(lay, lay.getNumGhosts()); "
            "pac = multiAgents.ReflexAgent(); "
            "ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]; "
            "steps = 0\n"
            "for _ in range(15):\n"
            "    if gs.isWin() or gs.isLose(): break\n"
            "    gs = gs.generateSuccessor(0, pac.getAction(gs))\n"
            "    for idx, g in enumerate(ghosts, 1):\n"
            "        if gs.isWin() or gs.isLose(): break\n"
            "        gs = gs.generateSuccessor(idx, g.getAction(gs))\n"
            "    steps += 1\n"
            "print(f'SIM_OK steps={steps} score={gs.getScore()}')"
        )
        sim_res = subprocess.run(
            [sys.executable, "-c", step_check],
            cwd=str(MULTIAGENT_DIR),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        print(f"  [OK] {filepath.name} | {res.stdout.strip()} | {sim_res.stdout.strip()}", flush=True)


def main():
    print("[1/4] Đang sinh 3 bản đồ thực nghiệm (.lay)...", flush=True)
    LAYOUTS_DIR.mkdir(parents=True, exist_ok=True)

    grid_25 = generate_search_maze(width=25, height=25, seed=42, num_clusters=3, dots_per_cluster=6)
    path_25 = LAYOUTS_DIR / "large_25x25.lay"
    save_layout(grid_25, path_25)
    print(f"  Đã ghi {path_25}", flush=True)

    grid_35 = generate_search_maze(width=35, height=35, seed=188, num_clusters=4, dots_per_cluster=6)
    path_35 = LAYOUTS_DIR / "xlarge_35x35.lay"
    save_layout(grid_35, path_35)
    print(f"  Đã ghi {path_35}", flush=True)

    grid_30 = generate_complex_ghosts_maze(width=30, height=30, seed=2026)
    path_30 = LAYOUTS_DIR / "complex_ghosts_30x30.lay"
    save_layout(grid_30, path_30)
    print(f"  Đã ghi {path_30}", flush=True)

    print("[2/4] Kiểm tra bản đồ large_25x25.lay...", flush=True)
    validate_layout(path_25, expected_w=25, expected_h=25, expected_ghosts=0, expected_capsules=0)

    print("[3/4] Kiểm tra bản đồ xlarge_35x35.lay...", flush=True)
    validate_layout(path_35, expected_w=35, expected_h=35, expected_ghosts=0, expected_capsules=0)

    print("[4/4] Kiểm tra bản đồ complex_ghosts_30x30.lay...", flush=True)
    validate_layout(path_30, expected_w=30, expected_h=30, expected_ghosts=4, expected_capsules=4)

    print("Hoàn tất sinh và xác minh 3 bản đồ tại:", LAYOUTS_DIR, flush=True)


if __name__ == "__main__":
    main()
