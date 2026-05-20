"""单个 (algo, env, seed) 训练任务的入口脚本

用法：
    python run_experiment.py --algo q --env MiniGrid-Dynamic-Obstacles-5x5-v0 --seed 0 --steps 100000

跑完把 log 落盘到 results/<algo>__<env>__seed<seed>.npz，方便后续画图。
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["q", "ppo"], required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out", default="results")
    # 一些算法相关参数
    ap.add_argument("--q-alpha", type=float, default=0.1)
    ap.add_argument("--q-gamma", type=float, default=0.99)
    ap.add_argument("--q-eps-decay-frac", type=float, default=0.5)
    ap.add_argument("--ppo-lr", type=float, default=3e-4)
    ap.add_argument("--ppo-rollout", type=int, default=1024)
    ap.add_argument("--ppo-minibatch", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--ppo-ent", type=float, default=0.01)
    ap.add_argument("--ppo-shape", type=float, default=0.1)
    # 不传 step-penalty 时，PPO 内部按 2/max_steps 自动估一个
    ap.add_argument("--ppo-step-pen", type=float, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.algo}__{args.env}__seed{args.seed}"
    out_path = os.path.join(args.out, f"{tag}.npz")

    t0 = time.time()
    if args.algo == "q":
        from q_learning import train_q_learning
        log = train_q_learning(args.env, args.seed, args.steps,
                               alpha=args.q_alpha, gamma=args.q_gamma,
                               eps_decay_frac=args.q_eps_decay_frac)
    else:
        from ppo import train_ppo, PPOConfig
        cfg = PPOConfig(rollout_steps=args.ppo_rollout,
                        minibatch_size=args.ppo_minibatch,
                        n_epochs=args.ppo_epochs,
                        lr=args.ppo_lr,
                        ent_coef=args.ppo_ent)
        log = train_ppo(args.env, args.seed, args.steps, config=cfg,
                        shaping_coef=args.ppo_shape,
                        step_penalty=args.ppo_step_pen)
    dt = time.time() - t0

    # 加点元信息
    meta = {
        "algo": args.algo, "env": args.env, "seed": args.seed,
        "steps": args.steps, "wall_seconds": dt,
    }
    np.savez(out_path,
             steps=log["steps"], returns=log["returns"], lengths=log["lengths"],
             success=log["success"],
             meta_keys=np.asarray(list(meta.keys())),
             meta_vals=np.asarray([str(v) for v in meta.values()]))
    n_eps = len(log["returns"])
    tail = log["success"][-min(100, n_eps):]
    print(f"DONE {tag}: {dt:.1f}s, {n_eps} eps, tail100 success={tail.mean():.2f}, "
          f"tail100 return={log['returns'][-min(100, n_eps):].mean():.3f}")


if __name__ == "__main__":
    main()
