"""PPO-Clip + GAE，从零实现

按照 Schulman 2017 的设定：
- Actor-Critic，两套独立 MLP；
- 广义优势估计 GAE-λ；
- Clipped surrogate objective；
- 每个 rollout 跑若干 epoch 的 minibatch SGD；
- 加 entropy bonus 防早熟。

不依赖任何 RL 库，只用 PyTorch + NumPy。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------

def _layer_init(layer, std=np.sqrt(2.0), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """两条独立支路。tanh 激活配合正交初始化是 PPO 比较稳的配方。"""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, n_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def policy(self, x):
        # 返回 logits，外面自己取 softmax / categorical
        return self.actor(x)

    def act(self, x):
        logits = self.actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        v = self.critic(x).squeeze(-1)
        return a, logp, v, dist.entropy()

    def evaluate(self, x, a):
        logits = self.actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(a)
        ent = dist.entropy()
        v = self.critic(x).squeeze(-1)
        return logp, v, ent


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    rollout_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    n_epochs: int = 4
    minibatch_size: int = 256
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


class RolloutBuffer:
    """简单的一条 trajectory 缓存。"""

    def __init__(self, T: int, obs_dim: int):
        self.obs = np.zeros((T, obs_dim), dtype=np.float32)
        self.actions = np.zeros(T, dtype=np.int64)
        self.logp = np.zeros(T, dtype=np.float32)
        self.rewards = np.zeros(T, dtype=np.float32)
        self.values = np.zeros(T, dtype=np.float32)
        self.dones = np.zeros(T, dtype=np.float32)  # 是否在该 step 之后 reset
        self.T = T

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        """从后往前算 GAE-λ。dones=1 时把下一步 bootstrap 截断。"""
        adv = np.zeros(self.T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(self.T)):
            mask = 1.0 - self.dones[t]
            next_v = last_value if t == self.T - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_v * mask - self.values[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
        returns = adv + self.values
        return adv, returns


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------

def _goal_pos(env):
    """从底层 MiniGrid 抓 goal 的格子坐标，用来算距离 shaping。"""
    g = env.unwrapped.grid
    for i in range(g.width):
        for j in range(g.height):
            cell = g.get(i, j)
            if cell is not None and cell.type == "goal":
                return (i, j)
    return None


def train_ppo(env_id: str, seed: int, total_env_steps: int,
              config: PPOConfig | None = None,
              hidden: int = 128,
              device: str = "cpu",
              shaping_coef: float = 0.1,
              step_penalty: float | None = None):
    """PPO 主循环，按 env step 计预算。

    训练 reward = env_r + shaping_coef*(d_prev - d_now) - step_penalty
        d 是 agent 到 goal 的曼哈顿距离；step_penalty 给 “原地转圈直到 timeout”
        加上一个稳定的负代价，打破 “躺平不动” 的局部最优。
        step_penalty=None 时按 2.0 / max_steps 自动估一个值，让满步长的 timeout
        episode 累积约 -2.0 的代价，规模和最大成功 reward 接近。
    报告里的 episode return 仍然记原始 env reward，不被这两个 trick 改变。
    """
    from env_utils import make_env, encode_ppo_features, ppo_feature_dim

    cfg = config if config is not None else PPOConfig()
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_env(env_id, seed=seed)
    obs, _ = env.reset(seed=seed)
    obs_dim = ppo_feature_dim(env)
    n_actions = env.action_space.n
    goal = _goal_pos(env)

    if step_penalty is None:
        step_penalty = 2.0 / float(env.unwrapped.max_steps)

    net = ActorCritic(obs_dim, n_actions, hidden=hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    buf = RolloutBuffer(cfg.rollout_steps, obs_dim)

    step = 0
    ep_return, ep_len = 0.0, 0
    log_steps, log_returns, log_lens, log_success = [], [], [], []

    feat = encode_ppo_features(obs, env)

    def _manh(env):
        if goal is None:
            return 0.0
        ax, ay = env.unwrapped.agent_pos
        return abs(int(ax) - goal[0]) + abs(int(ay) - goal[1])

    dist_prev = _manh(env)

    while step < total_env_steps:
        # ---- rollout ----
        for t in range(cfg.rollout_steps):
            with torch.no_grad():
                x = torch.from_numpy(feat).unsqueeze(0).to(device)
                a, logp, v, _ = net.act(x)
            a_i = int(a.item())
            obs_next, r, term, trunc, _ = env.step(a_i)
            done = bool(term or trunc)

            # 训练用 reward = 原始 reward + shaping - step_penalty。日志里记的是原始 reward。
            dist_now = _manh(env) if not done else dist_prev
            shaped_r = float(r) + shaping_coef * (dist_prev - dist_now) - step_penalty
            dist_prev = dist_now

            buf.obs[t] = feat
            buf.actions[t] = a_i
            buf.logp[t] = float(logp.item())
            buf.rewards[t] = float(shaped_r)
            buf.values[t] = float(v.item())
            buf.dones[t] = 1.0 if done else 0.0

            step += 1
            ep_return += float(r)  # log 用原始 reward
            ep_len += 1

            if done:
                success = bool(term and r > 0)
                log_steps.append(step)
                log_returns.append(ep_return)
                log_lens.append(ep_len)
                log_success.append(int(success))
                obs, _ = env.reset()
                ep_return, ep_len = 0.0, 0
                feat = encode_ppo_features(obs, env)
                dist_prev = _manh(env)
            else:
                feat = encode_ppo_features(obs_next, env)

            if step >= total_env_steps:
                # rollout 提前截断；不足的位置不参与更新
                buf_used = t + 1
                break
        else:
            buf_used = cfg.rollout_steps

        # ---- 估算最后一个 step 之后的 bootstrap value ----
        with torch.no_grad():
            last_v = float(net.value(torch.from_numpy(feat).unsqueeze(0).to(device)).item())

        # 只在已填充的部分上算 GAE
        rewards = buf.rewards[:buf_used]
        values = buf.values[:buf_used]
        dones = buf.dones[:buf_used]
        adv = np.zeros(buf_used, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(buf_used)):
            mask = 1.0 - dones[t]
            next_v = last_v if t == buf_used - 1 else values[t + 1]
            delta = rewards[t] + cfg.gamma * next_v * mask - values[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
            adv[t] = gae
        returns = adv + values

        # 标准化 advantage
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # ---- PPO update ----
        b_obs = torch.from_numpy(buf.obs[:buf_used]).to(device)
        b_act = torch.from_numpy(buf.actions[:buf_used]).to(device)
        b_logp = torch.from_numpy(buf.logp[:buf_used]).to(device)
        b_adv = torch.from_numpy(adv).to(device)
        b_ret = torch.from_numpy(returns).to(device)
        b_val_old = torch.from_numpy(values).to(device)

        idx = np.arange(buf_used)
        mb_size = min(cfg.minibatch_size, buf_used)
        for _ in range(cfg.n_epochs):
            np.random.shuffle(idx)
            for start in range(0, buf_used, mb_size):
                mb = idx[start:start + mb_size]
                mb_t = torch.from_numpy(mb).to(device)

                new_logp, new_v, ent = net.evaluate(b_obs[mb_t], b_act[mb_t])
                ratio = torch.exp(new_logp - b_logp[mb_t])
                # clipped surrogate
                surr1 = ratio * b_adv[mb_t]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[mb_t]
                pi_loss = -torch.min(surr1, surr2).mean()

                # value loss with clipping
                v_clipped = b_val_old[mb_t] + torch.clamp(new_v - b_val_old[mb_t], -cfg.clip_eps, cfg.clip_eps)
                v_loss = 0.5 * torch.max((new_v - b_ret[mb_t]) ** 2, (v_clipped - b_ret[mb_t]) ** 2).mean()

                ent_loss = -ent.mean()
                loss = pi_loss + cfg.vf_coef * v_loss + cfg.ent_coef * ent_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()

    env.close()
    return {
        "steps": np.asarray(log_steps, dtype=np.int64),
        "returns": np.asarray(log_returns, dtype=np.float32),
        "lengths": np.asarray(log_lens, dtype=np.int64),
        "success": np.asarray(log_success, dtype=np.int64),
    }
