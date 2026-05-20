"""表格 Q-Learning

只用 NumPy 写的 ε-greedy Q-learning，没用任何 RL 库。
状态编码见 env_utils.encode_tabular_state。
"""

from __future__ import annotations

import numpy as np


class TabularQAgent:
    """ε-greedy Q-learning，状态由整数 id 表示，动作离散。

    Q-table 用 dict 而不是 np.ndarray：状态编码后的整数虽然有上界，
    但实际只有少量状态会被访问，dict 既省内存也方便观察访问覆盖。
    """

    def __init__(self, n_actions: int, alpha: float = 0.1, gamma: float = 0.99,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 50_000, seed: int = 0):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.rng = np.random.default_rng(seed)
        self.Q: dict[int, np.ndarray] = {}

    # ---- Q-table 访问 ------------------------------------------------------

    def _get_q(self, s: int) -> np.ndarray:
        # 缺省值为 0：让未访问过的状态对所有动作的估值都相等
        q = self.Q.get(s)
        if q is None:
            q = np.zeros(self.n_actions, dtype=np.float64)
            self.Q[s] = q
        return q

    # ---- ε 调度 ------------------------------------------------------------

    def epsilon(self, step: int) -> float:
        # 线性退火到 eps_end，之后维持不变
        if step >= self.eps_decay_steps:
            return self.eps_end
        frac = step / max(1, self.eps_decay_steps)
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    # ---- 行为 + 学习 -------------------------------------------------------

    def act(self, s: int, step: int) -> int:
        if self.rng.random() < self.epsilon(step):
            return int(self.rng.integers(self.n_actions))
        q = self._get_q(s)
        # 多个并列最大值时随机选一个，避免被初始化偏置卡死
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def greedy(self, s: int) -> int:
        q = self._get_q(s)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> float:
        """标准 Q-learning：Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]"""
        q_sa = self._get_q(s)[a]
        if done:
            target = r
        else:
            target = r + self.gamma * float(self._get_q(s_next).max())
        td = target - q_sa
        self.Q[s][a] = q_sa + self.alpha * td
        return td

    # ---- 工具 --------------------------------------------------------------

    def num_states(self) -> int:
        return len(self.Q)


def train_q_learning(env_id: str, seed: int,
                     total_env_steps: int,
                     alpha: float = 0.1, gamma: float = 0.99,
                     eps_start: float = 1.0, eps_end: float = 0.05,
                     eps_decay_frac: float = 0.5,
                     log_every: int = 1_000):
    """跑一条 Q-learning 训练曲线。

    返回 (steps, episode_returns, episode_lengths, success_flags, agent)。
    每条记录对应一个完整 episode 结束的时刻。
    """
    from env_utils import make_env, encode_tabular_state

    env = make_env(env_id, seed=seed)
    obs, _ = env.reset(seed=seed)

    agent = TabularQAgent(
        n_actions=env.action_space.n,
        alpha=alpha, gamma=gamma,
        eps_start=eps_start, eps_end=eps_end,
        eps_decay_steps=int(total_env_steps * eps_decay_frac),
        seed=seed,
    )

    s = encode_tabular_state(obs, env)
    ep_return, ep_len = 0.0, 0
    log_steps, log_returns, log_lens, log_success = [], [], [], []
    step = 0

    while step < total_env_steps:
        a = agent.act(s, step)
        obs_next, r, term, trunc, _ = env.step(a)
        done = bool(term or trunc)
        s_next = encode_tabular_state(obs_next, env)

        agent.update(s, a, float(r), s_next, term)  # 注意：truncation 不算 terminal
        step += 1
        ep_return += float(r)
        ep_len += 1

        if done:
            # 区分“到达终点”和“撞死/超时”。MiniGrid 撞球时 r=-1；到目标时 r>0。
            success = bool(term and r > 0)
            log_steps.append(step)
            log_returns.append(ep_return)
            log_lens.append(ep_len)
            log_success.append(int(success))
            obs, _ = env.reset()
            s = encode_tabular_state(obs, env)
            ep_return, ep_len = 0.0, 0
        else:
            s = s_next

    env.close()
    return {
        "steps": np.asarray(log_steps, dtype=np.int64),
        "returns": np.asarray(log_returns, dtype=np.float32),
        "lengths": np.asarray(log_lens, dtype=np.int64),
        "success": np.asarray(log_success, dtype=np.int64),
        "n_states_visited": agent.num_states(),
    }
