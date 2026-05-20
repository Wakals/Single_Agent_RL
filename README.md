# Single-Agent RL on MiniGrid Dynamic Obstacles

多智能体基础课程个人项目（题目 3）：在 MiniGrid Dynamic Obstacles 系列环境上，
从零实现表格 Q-Learning 与 PPO-Clip + GAE，并在 4 个难度递增的子环境上对比两者。

完整实验设计、MDP 形式化与结果分析见 `template.pdf`。
代码仓库：<https://github.com/Wakals/Single_Agent_RL>

## 环境配置

```bash
conda create -n solo_rl python=3.10 -y
conda activate solo_rl
pip install -r requirements.txt
```

依赖：`minigrid`, `gymnasium`, `numpy`, `matplotlib`, `torch`。
不依赖任何强化学习库（Stable-Baselines3 / RLlib / CleanRL 等）。

## 运行

跑单条训练任务：

```bash
cd code
python run_experiment.py --algo q   --env MiniGrid-Dynamic-Obstacles-5x5-v0 --seed 0 --steps 100000
python run_experiment.py --algo ppo --env MiniGrid-Dynamic-Obstacles-5x5-v0 --seed 0 --steps 100000
```

一次性跑全部 24 个 (algo, env, seed) 组合，默认 8 路并行：

```bash
cd code
bash run_all.sh
# 或自定并行度
N_PAR=4 bash run_all.sh
```

跑完后用学习曲线和指标汇总：

```bash
python plot_results.py
```

会把 `results/*.npz` 重新读入，输出 `figs/` 下的学习曲线，
以及 `results/metrics.json` 中的成功率 / return / 80% 成功步数。

## 文件夹结构

```
solo_project/
├── README.md
├── requirements.txt
├── template.tex / template.pdf   报告源码与编译产物
├── project_instruction.pdf       题目原文
├── figs/                         学习曲线图
└── code/
    ├── env_utils.py              环境构造、tabular 状态编码、PPO 特征编码
    ├── q_learning.py             表格 Q-Learning（含训练循环）
    ├── ppo.py                    PPO-Clip + GAE（含训练循环）
    ├── run_experiment.py         单条训练任务命令行入口
    ├── run_all.sh                3 seeds × 4 envs × 2 algos 并行启动
    ├── plot_results.py           读 results/*.npz 出曲线 / 指标
    ├── logs/                     每条 run 的 stdout（gitignore）
    └── results/                  每条 run 的 npz + metrics.json（gitignore）
```

## 实验环境

四个目标环境：

- `MiniGrid-Dynamic-Obstacles-5x5-v0`
- `MiniGrid-Dynamic-Obstacles-Random-5x5-v0`
- `MiniGrid-Dynamic-Obstacles-8x8-v0`
- `MiniGrid-Dynamic-Obstacles-16x16-v0`

均经过 `SymbolicObsWrapper` 包装。具体的预算与超参数见 `template.pdf` 表 2。
