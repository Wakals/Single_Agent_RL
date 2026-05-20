"""环境与状态编码工具

把 MiniGrid Dynamic Obstacles + SymbolicObsWrapper 包成两份接口：
- 表格 Q-learning 想要一个紧凑的离散状态索引；
- PPO 想要一个固定长度的浮点特征向量。

两份编码使用同一组观测，避免训练/评估时口径不一致。
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from minigrid.wrappers import SymbolicObsWrapper


# MiniGrid 中物体的整数编号
OBJ_WALL = 2
OBJ_BALL = 6   # Dynamic Obstacles 用 ball 当作障碍
OBJ_GOAL = 8
OBJ_AGENT = 10

# 朝向 -> (dx, dy)。MiniGrid 默认 0:右, 1:下, 2:左, 3:上
DIR_TO_VEC = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.int32)


ENV_IDS = [
    "MiniGrid-Dynamic-Obstacles-5x5-v0",
    "MiniGrid-Dynamic-Obstacles-Random-5x5-v0",
    "MiniGrid-Dynamic-Obstacles-8x8-v0",
    "MiniGrid-Dynamic-Obstacles-16x16-v0",
]


def make_env(env_id: str, seed: int | None = None):
    """构造一个带 SymbolicObsWrapper 的环境实例。"""
    env = gym.make(env_id)
    env = SymbolicObsWrapper(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def get_grid_size(env) -> int:
    """读取底层 MiniGrid 网格边长（包括外墙）。"""
    return env.unwrapped.width


# ---------------------------------------------------------------------------
# 表格 Q-learning：把观测压成一个整数索引
# ---------------------------------------------------------------------------

def _local_obstacle_bits(obs_image: np.ndarray, agent_pos, agent_dir: int) -> tuple[int, int, int]:
    """以 agent 朝向为参考，返回 (前/左/右) 三格是否是障碍。

    越界或撞墙也视作不可走（按 1 处理），让 agent 学到“贴墙”行为。
    """
    ax, ay = agent_pos
    H, W = obs_image.shape[:2]
    bits = []
    # 朝向向量
    fwd = DIR_TO_VEC[agent_dir]
    # 相对朝向左转（dir-1 mod 4）和右转（dir+1 mod 4）
    left = DIR_TO_VEC[(agent_dir - 1) % 4]
    right = DIR_TO_VEC[(agent_dir + 1) % 4]
    for vec in (fwd, left, right):
        nx, ny = ax + int(vec[0]), ay + int(vec[1])
        if nx < 0 or ny < 0 or nx >= H or ny >= W:
            bits.append(1)
            continue
        cell = obs_image[nx, ny, 2]
        bits.append(1 if cell == OBJ_BALL or cell == OBJ_WALL else 0)
    return bits[0], bits[1], bits[2]


def encode_tabular_state(obs, env) -> int:
    """把观测编成 Q-table 的一个整数 key。

    state = (ax, ay, dir, obs_front, obs_left, obs_right)
    然后 mix 进一个整数里，方便用 dict / array 索引。
    """
    image = obs["image"]
    direction = int(obs["direction"]) if np.ndim(obs["direction"]) == 0 else int(obs["direction"].item())
    ax, ay = env.unwrapped.agent_pos
    of, ol, orr = _local_obstacle_bits(image, (int(ax), int(ay)), direction)
    W = image.shape[0]
    # 0 <= ax,ay < W；0 <= dir < 4；of/ol/orr in {0,1}
    return (((((int(ax) * W) + int(ay)) * 4 + direction) * 2 + of) * 2 + ol) * 2 + orr


def tabular_state_space_size(grid_size: int) -> int:
    """理论上的表格状态空间大小，按照我们当前的编码（含墙的格子也算）。"""
    return grid_size * grid_size * 4 * 2 * 2 * 2


# ---------------------------------------------------------------------------
# PPO：固定长度的浮点向量
# ---------------------------------------------------------------------------

def encode_ppo_features(obs, env) -> np.ndarray:
    """把观测拍平成一个一维 float32 向量。

    把 channel-2 的物体 id 拆成 4 个 one-hot 通道 (wall/ball/goal/agent)，
    再接一个 4 维的方向 one-hot。
    """
    image = obs["image"]  # (H, W, 3)
    obj = image[:, :, 2]
    wall = (obj == OBJ_WALL).astype(np.float32)
    ball = (obj == OBJ_BALL).astype(np.float32)
    goal = (obj == OBJ_GOAL).astype(np.float32)
    agent = (obj == OBJ_AGENT).astype(np.float32)
    grid = np.stack([wall, ball, goal, agent], axis=-1).reshape(-1)
    direction = int(obs["direction"]) if np.ndim(obs["direction"]) == 0 else int(obs["direction"].item())
    dir_onehot = np.zeros(4, dtype=np.float32)
    dir_onehot[direction] = 1.0
    return np.concatenate([grid, dir_onehot], axis=0)


def ppo_feature_dim(env) -> int:
    """根据 env 大小算出 PPO 输入维度。"""
    W = get_grid_size(env)
    return W * W * 4 + 4
