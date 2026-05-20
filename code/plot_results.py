"""读取 results/ 下所有 npz，画学习曲线并把指标整理成表格。

生成的文件：
- figs/learning_curves_<env>.png   每个 env 一张图，对比 Q vs PPO
- figs/learning_curves_grid.png    一张大图，2x2 排列所有 env
- results/metrics.json             表格化指标，给 LaTeX 用

学习曲线是 “按 env step 重新对齐 + 滑动平均 + 多 seed 平均/std” 的 episode return。
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(os.path.dirname(HERE), "figs")
os.makedirs(FIGS, exist_ok=True)


ENV_TITLE = {
    "MiniGrid-Dynamic-Obstacles-5x5-v0": "Dynamic-Obstacles 5x5",
    "MiniGrid-Dynamic-Obstacles-Random-5x5-v0": "Dynamic-Obstacles Random-5x5",
    "MiniGrid-Dynamic-Obstacles-8x8-v0": "Dynamic-Obstacles 8x8",
    "MiniGrid-Dynamic-Obstacles-16x16-v0": "Dynamic-Obstacles 16x16",
}
ENV_ORDER = list(ENV_TITLE.keys())

ALGO_COLOR = {"q": "tab:blue", "ppo": "tab:red"}
ALGO_LABEL = {"q": "Tabular Q-Learning", "ppo": "PPO-Clip"}


def _resample_to_grid(steps, returns, x_grid):
    """把按 episode 索引的 (steps, returns) 重采样到一条等间距 x_grid。

    用 “截至 step 的最近若干 episode 的 mean return” 做平滑。
    """
    if len(steps) == 0:
        return np.full_like(x_grid, np.nan, dtype=np.float64)
    out = np.full_like(x_grid, np.nan, dtype=np.float64)
    cum_returns = np.cumsum(returns)
    # 找出每个 x_grid 点对应的 episode index（最后一个 step <= x）
    idx = np.searchsorted(steps, x_grid, side="right") - 1
    window = max(1, len(steps) // 50)
    for k in range(len(x_grid)):
        i = idx[k]
        if i < 0:
            continue
        lo = max(0, i - window + 1)
        out[k] = (cum_returns[i] - (cum_returns[lo - 1] if lo > 0 else 0.0)) / (i - lo + 1)
    return out


def load_runs():
    """按 (algo, env) 把每个 seed 的 run 收集起来。"""
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RESULTS, "*.npz"))):
        base = os.path.basename(f).replace(".npz", "")
        algo, env, seed_str = base.split("__")
        seed = int(seed_str.replace("seed", ""))
        data = np.load(f, allow_pickle=True)
        # meta 字段是平行的 key/val 数组
        meta = {}
        if "meta_keys" in data.files:
            for k, v in zip(data["meta_keys"], data["meta_vals"]):
                meta[str(k)] = str(v)
        runs[(algo, env)].append({
            "seed": seed,
            "steps": data["steps"],
            "returns": data["returns"],
            "lengths": data["lengths"],
            "success": data["success"],
            "wall_seconds": float(meta.get("wall_seconds", "nan")),
        })
    return runs


def plot_single_env(ax, runs, env_id, total_steps):
    """画一个 env 的学习曲线（Q vs PPO，对齐+均值+std band）。"""
    x_grid = np.linspace(0, total_steps, 200)
    for algo in ("q", "ppo"):
        key = (algo, env_id)
        if key not in runs:
            continue
        curves = []
        for r in runs[key]:
            curves.append(_resample_to_grid(r["steps"], r["returns"], x_grid))
        curves = np.stack(curves, axis=0)
        mean = np.nanmean(curves, axis=0)
        std = np.nanstd(curves, axis=0)
        ax.plot(x_grid, mean, color=ALGO_COLOR[algo], label=ALGO_LABEL[algo], lw=1.5)
        ax.fill_between(x_grid, mean - std, mean + std, color=ALGO_COLOR[algo], alpha=0.18)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return (raw env reward)")
    ax.set_title(ENV_TITLE.get(env_id, env_id))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)


def compute_metrics(runs):
    """整理出报告里要用的指标：
    - tail_success: 最后 100 个 episode 的成功率，3 seed 平均±std
    - tail_return: 最后 100 个 episode 的 return，3 seed 平均±std
    - first_solve_step: 第一次出现“连续 50 个 episode 成功率 ≥ 0.8”的 step
    - wall_seconds (来自 npz meta，需要补；这里跳过)
    """
    out = {}
    for (algo, env), records in runs.items():
        tail_succ, tail_ret, first_solve = [], [], []
        for r in records:
            n = len(r["returns"])
            t = min(100, n)
            if t > 0:
                tail_succ.append(float(r["success"][-t:].mean()))
                tail_ret.append(float(r["returns"][-t:].mean()))
            # first_solve：用 50 步滑窗
            w = 50
            solve = None
            if n >= w:
                csum = np.cumsum(r["success"])
                roll = (csum[w-1:] - np.concatenate(([0], csum[:-w]))) / w
                idx = np.where(roll >= 0.8)[0]
                if len(idx) > 0:
                    # idx[0] 是窗口右端的 episode index；对应到 step
                    ep_idx = idx[0] + w - 1
                    solve = int(r["steps"][ep_idx])
            first_solve.append(solve)
        walls = [r.get("wall_seconds", float("nan")) for r in records]
        walls = [w for w in walls if not np.isnan(w)]
        out[f"{algo}__{env}"] = {
            "tail_success_mean": float(np.mean(tail_succ)) if tail_succ else None,
            "tail_success_std":  float(np.std(tail_succ))  if tail_succ else None,
            "tail_return_mean":  float(np.mean(tail_ret))  if tail_ret  else None,
            "tail_return_std":   float(np.std(tail_ret))   if tail_ret  else None,
            "first_solve_per_seed": first_solve,
            "wall_seconds_mean": float(np.mean(walls)) if walls else None,
            "n_seeds": len(records),
        }
    return out


def main():
    runs = load_runs()
    if not runs:
        print("no runs found in", RESULTS)
        return

    # 每个 env 单独一张，再拼一张 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, env in enumerate(ENV_ORDER):
        # 该 env 下任一 seed 的最大 step 作为 x 轴上限
        max_step = 0
        for algo in ("q", "ppo"):
            for r in runs.get((algo, env), []):
                if len(r["steps"]):
                    max_step = max(max_step, int(r["steps"][-1]))
        if max_step == 0:
            continue
        ax = axes[i // 2, i % 2]
        plot_single_env(ax, runs, env, max_step)

        # 也存单图
        fig_s, ax_s = plt.subplots(figsize=(6, 4))
        plot_single_env(ax_s, runs, env, max_step)
        fig_s.tight_layout()
        fig_s.savefig(os.path.join(FIGS, f"learning_curve_{env}.png"), dpi=150)
        plt.close(fig_s)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "learning_curves_grid.png"), dpi=150)
    plt.close(fig)

    metrics = compute_metrics(runs)
    with open(os.path.join(RESULTS, "metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=2, sort_keys=True)
    print("Saved figs to", FIGS, "and metrics to", os.path.join(RESULTS, "metrics.json"))
    # 打印一个简要表
    print()
    print(f"{'algo':5} {'env':45} {'succ':>8} {'ret':>8} {'solve@step':>12}")
    for env in ENV_ORDER:
        for algo in ("q", "ppo"):
            key = f"{algo}__{env}"
            if key not in metrics:
                continue
            m = metrics[key]
            solve_vals = [s for s in m["first_solve_per_seed"] if s is not None]
            solve_str = f"{int(np.mean(solve_vals)):>10}" if solve_vals else "      n/a"
            print(f"{algo:5} {env:45} "
                  f"{m['tail_success_mean']:.2f}±{m['tail_success_std']:.2f} "
                  f"{m['tail_return_mean']:+.2f}±{m['tail_return_std']:.2f} "
                  f"{solve_str}")


if __name__ == "__main__":
    main()
