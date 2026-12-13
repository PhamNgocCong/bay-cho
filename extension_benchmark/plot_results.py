"""
plot_results.py
---------------
Đọc các tệp CSV kết quả trong extension_benchmark/results/ bằng pandas và tự động
vẽ, lưu 4 bộ biểu đồ so sánh độ phân giải cao (.png, 300 DPI) vào extension_benchmark/charts/:
1. search_nodes_time.png      : Biểu đồ cột so sánh Nodes Expanded & Execution Time (nhóm Search P1).
2. search_path_memory.png     : Biểu đồ cột so sánh Path Length & Peak Memory (nhóm Search P1).
3. multiagent_comparison.png  : Biểu đồ 2x2 so sánh Nodes, Time, Score & Win Rate (nhóm Multiagent P2).
4. rl_learning_curve.png      : Đường cong học tập (Learning Curve) Tabular vs Approximate Q-Learning (nhóm RL P3).
"""

import os
import tempfile
from pathlib import Path

# Đảm bảo matplotlib dùng backend không đồ họa và thư mục cache ghi được
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = BASE_DIR / "charts"

GRAYS = ["#2b2b2b", "#5e5e5e", "#8f8f8f", "#bcbcbc", "#e3e3e3"]  # in đen trắng vẫn phân biệt được
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 10


def _annotate_bars(ax, fmt="{:.0f}", fontsize=8, rotation=0):
    """Hiển thị nhãn số liệu ngay trên đỉnh mỗi cột trong biểu đồ."""
    for patch in ax.patches:
        height = patch.get_height()
        if pd.isna(height) or height == 0:
            continue
        ax.annotate(
            fmt.format(height),
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=rotation,
            xytext=(0, 3),
            textcoords="offset points",
        )


def plot_search_charts():
    df = pd.read_csv(RESULTS_DIR / "search_benchmark.csv")
    df["Execution Time (ms)"] = df["Execution Time (s)"] * 1000.0
    df["Peak Memory (KB)"] = df["Peak Memory (MB)"] * 1024.0

    algo_order = ["DFS", "BFS", "UCS", "A* (Manhattan)", "A* (ALT Landmark)"]
    palette = ["#4d4d4d", "#c8c8c8"]

    # 1. Biểu đồ cột so sánh Nodes Expanded & Execution Time (ms)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df, x="Algorithm", y="Nodes Expanded", hue="Layout",
        order=algo_order, palette=palette, ax=axes[0],
    )
    axes[0].set_title("So sánh số nút mở rộng (Nodes Expanded)")
    axes[0].set_xlabel("Thuật toán Search")
    axes[0].set_ylabel("Nodes Expanded (trung bình 20 lần)")
    axes[0].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[0], fmt="{:.0f}", fontsize=8)
    axes[0].legend(title="Bản đồ")

    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df, x="Algorithm", y="Execution Time (ms)", hue="Layout",
        order=algo_order, palette=palette, ax=axes[1],
    )
    axes[1].set_title("So sánh thời gian thực thi (Execution Time)")
    axes[1].set_xlabel("Thuật toán Search")
    axes[1].set_ylabel("Thời gian thực thi (ms)")
    axes[1].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[1], fmt="{:.2f}", fontsize=8)
    axes[1].legend(title="Bản đồ")

    fig.suptitle("Nhóm Search (P1): Nodes Expanded & Thời gian trên mê cung lớn (25x25 vs 35x35)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out1 = CHARTS_DIR / "search_nodes_time.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Chart] Đã lưu {out1}", flush=True)

    # 2. Biểu đồ cột so sánh Path Length & Peak Memory (KB)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df, x="Algorithm", y="Path Length/Steps", hue="Layout",
        order=algo_order, palette=palette, ax=axes[0],
    )
    axes[0].set_title("So sánh độ dài đường đi (Path Length)")
    axes[0].set_xlabel("Thuật toán Search")
    axes[0].set_ylabel("Số bước đi (Steps)")
    axes[0].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[0], fmt="{:.0f}", fontsize=8)
    axes[0].legend(title="Bản đồ")

    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df, x="Algorithm", y="Peak Memory (KB)", hue="Layout",
        order=algo_order, palette=palette, ax=axes[1],
    )
    axes[1].set_title("So sánh bộ nhớ đỉnh (Peak Memory)")
    axes[1].set_xlabel("Thuật toán Search")
    axes[1].set_ylabel("Peak Memory (KB)")
    axes[1].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[1], fmt="{:.1f}", fontsize=8)
    axes[1].legend(title="Bản đồ")

    fig.suptitle("Nhóm Search (P1): Độ tối ưu đường đi & Bộ nhớ tiêu thụ (25x25 vs 35x35)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out2 = CHARTS_DIR / "search_path_memory.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Chart] Đã lưu {out2}", flush=True)


def plot_multiagent_charts():
    df = pd.read_csv(RESULTS_DIR / "multiagent_benchmark.csv")
    algo_order = ["Reflex", "Minimax (d=2)", "Alpha-Beta (d=2)", "Alpha-Beta (d=3)", "Expectimax (d=2)"]

    df_30 = df[df["Layout"] == "complex_ghosts_30x30"].copy()
    df_full = df[df["Layout"] == "smallClassic"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    palette_30 = ["#4d4d4d", "#c8c8c8"]

    # Top-Left: Nodes Expanded trên bản đồ lớn 30x30 (thang log để thấy rõ từ Reflex đến Alpha-Beta d=3)
    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df_30, x="Algorithm", y="Nodes Expanded", hue="Scenario",
        order=algo_order, palette=palette_30, ax=axes[0, 0],
    )
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(5, 500000)
    axes[0, 0].set_title("Số nút mở rộng trên complex_ghosts_30x30 (thang log)")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Nodes Expanded (log scale)")
    axes[0, 0].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[0, 0], fmt="{:.0f}", fontsize=7.5)
    axes[0, 0].legend(title="Kịch bản 30x30", fontsize=8, loc="upper center", ncol=2, framealpha=0.95)

    # Top-Right: Execution Time (s) trên complex_ghosts_30x30
    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df_30, x="Algorithm", y="Execution Time (s)", hue="Scenario",
        order=algo_order, palette=palette_30, ax=axes[0, 1],
    )
    axes[0, 1].set_ylim(0, df_30["Execution Time (s)"].max() * 1.4)
    axes[0, 1].set_title("Thời gian thực thi trên complex_ghosts_30x30")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Execution Time (s)")
    axes[0, 1].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[0, 1], fmt="{:.2f}", fontsize=8)
    axes[0, 1].legend(title="Kịch bản 30x30", fontsize=8, loc="upper right", framealpha=0.9)

    # Bottom-Left: Average Score toàn ván (smallClassic, 2 ma)
    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df_full, x="Algorithm", y="Average Score",
        order=algo_order, hue="Algorithm", palette=GRAYS, legend=False, ax=axes[1, 0],
    )
    axes[1, 0].set_title("Điểm trung bình toàn ván (smallClassic, 2 ma)")
    axes[1, 0].set_xlabel("Tác tử Multiagent")
    axes[1, 0].set_ylabel("Average Score")
    axes[1, 0].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[1, 0], fmt="{:.1f}", fontsize=8)
    std = df_full.set_index("Algorithm").loc[algo_order]
    axes[1, 0].errorbar(range(len(std)), std["Average Score"], yerr=std["Score Std"], fmt="none", ecolor="black", capsize=4)

    # Bottom-Right: Win Rate (%) toàn ván (smallClassic, 2 ma)
    sns.barplot(
        edgecolor="black", linewidth=0.6,
        data=df_full, x="Algorithm", y="Win Rate (%)",
        order=algo_order, hue="Algorithm", palette=GRAYS, legend=False, ax=axes[1, 1],
    )
    axes[1, 1].set_ylim(0, 115)
    axes[1, 1].set_title("Tỷ lệ thắng toàn ván — Win Rate (smallClassic, 2 ma)")
    axes[1, 1].set_xlabel("Tác tử Multiagent")
    axes[1, 1].set_ylabel("Win Rate (%)")
    axes[1, 1].tick_params(axis="x", rotation=18)
    _annotate_bars(axes[1, 1], fmt="{:.1f}%", fontsize=8)

    fig.suptitle("Nhóm Multiagent (P2): So sánh Reflex, Minimax, Alpha-Beta (d=2,3) & Expectimax", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = CHARTS_DIR / "multiagent_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Chart] Đã lưu {out}", flush=True)


def plot_rl_learning_curves():
    df = pd.read_csv(RESULTS_DIR / "rl_benchmark.csv")
    df_small = df[df["Layout"] == "smallGrid"].copy()
    df_large = df[df["Layout"] == "complex_ghosts_30x30"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    palette = {"Tabular Q-Learning": "#000000", "Approximate Q-Learning": "#8a8a8a"}

    # Top-Left: Average Score theo episode trên smallGrid
    sns.lineplot(
        data=df_small, x="Episodes", y="Average Score", hue="Algorithm",
        style="Algorithm", markers=True, dashes=False, linewidth=2.3, markersize=7,
        palette=palette, ax=axes[0, 0],
    )
    axes[0, 0].set_title("Learning Curve — Average Score (smallGrid, 1 ma)")
    axes[0, 0].set_xlabel("Số Episode huấn luyện")
    axes[0, 0].set_ylabel("Average Score (100 ván test)")
    axes[0, 0].legend(title="Thuật toán RL")

    # Top-Right: Win Rate (%) theo episode trên smallGrid
    sns.lineplot(
        data=df_small, x="Episodes", y="Win Rate (%)", hue="Algorithm",
        style="Algorithm", markers=True, dashes=False, linewidth=2.3, markersize=7,
        palette=palette, ax=axes[0, 1],
    )
    axes[0, 1].set_ylim(-5, 108)
    axes[0, 1].set_title("Learning Curve — Win Rate (%) (smallGrid, 1 ma)")
    axes[0, 1].set_xlabel("Số Episode huấn luyện")
    axes[0, 1].set_ylabel("Win Rate (%)")
    axes[0, 1].legend(title="Thuật toán RL")

    # Bottom-Left: Average Score theo episode trên bản đồ lớn complex_ghosts_30x30 (4 ma)
    sns.lineplot(
        data=df_large, x="Episodes", y="Average Score", hue="Algorithm",
        style="Algorithm", markers=True, dashes=False, linewidth=2.3, markersize=7,
        palette=palette, ax=axes[1, 0],
    )
    sns.lineplot(
        data=df_large, x="Episodes", y="Win Rate (%)", hue="Algorithm", palette=palette,
        marker="o", linestyle=":", legend=False, ax=(win_ax := axes[1, 0].twinx()),
    )
    win_ax.set_ylim(-5, 108)
    win_ax.set_ylabel("Win Rate (%) — đường chấm")
    win_ax.grid(False)
    axes[1, 0].set_title("Khả năng mở rộng — Average Score (complex_ghosts_30x30, 4 ma)")
    axes[1, 0].set_xlabel("Số Episode huấn luyện")
    axes[1, 0].set_ylabel("Average Score (30 ván test)")
    axes[1, 0].legend(title="Thuật toán RL")

    # Bottom-Right: Số tham số / cặp (s, a) đã lưu trữ theo episode (thang log) trên smallGrid
    sns.lineplot(
        data=df_small[df_small["Episodes"] > 0], x="Episodes", y="Nodes Expanded", hue="Algorithm",
        style="Algorithm", markers=True, dashes=False, linewidth=2.3, markersize=7,
        palette=palette, ax=axes[1, 1],
    )
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Quy mô bộ nhớ tham số học được (Q-entries vs Weights, log)")
    axes[1, 1].set_xlabel("Số Episode huấn luyện")
    axes[1, 1].set_ylabel("Số mục Q(s,a) / Trọng số đặc trưng")
    axes[1, 1].legend(title="Thuật toán RL")

    fig.suptitle("Nhóm RL (P3): So sánh tốc độ hội tụ Tabular Q-Learning vs Approximate Q-Learning", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = CHARTS_DIR / "rl_learning_curve.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Chart] Đã lưu {out}", flush=True)


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Đang vẽ và xuất các biểu đồ 300 DPI vào:", CHARTS_DIR, flush=True)
    plot_search_charts()
    plot_multiagent_charts()
    plot_rl_learning_curves()
    plot_pipeline()
    print("Hoàn tất xuất toàn bộ biểu đồ!", flush=True)



def plot_pipeline():
    """Sơ đồ quy trình thực nghiệm (khớp các tệp trong extension_benchmark/)."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set(xlim=(0, 100), ylim=(0, 34))
    ax.axis("off")

    def box(x, y, text, w=17, h=8):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="black", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "->", "color": "black"})

    box(0, 13, "map_generator.py\nsinh bản đồ")
    for y, name in ((24, "Search (P1)"), (13, "Multiagent (P2)"), (2, "RL (P3)")):
        box(27, y, name)
        arrow(17, 17, 27, y + 4)
        arrow(44, y + 4, 54, 17)
    ax.text(35.5, 33, "run_experiments.py", ha="center", fontsize=9, style="italic")
    box(54, 13, "results/*.csv", w=18)
    box(81, 13, "plot_results.py\nbiểu đồ", w=18)
    arrow(72, 17, 81, 17)
    fig.savefig(CHARTS_DIR / "pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
