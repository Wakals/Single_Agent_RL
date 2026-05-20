#!/usr/bin/env bash
# 跑全部 (algo, env, seed) 组合，并行 N_PAR 个进程
# 用法：bash run_all.sh

set -e
cd "$(dirname "$0")"

mkdir -p results logs

N_PAR=${N_PAR:-6}     # 同时跑几条进程
RESULT_DIR=results

# 每个 env 的训练预算（env step 数）
# 顺序：5x5, Random-5x5, 8x8, 16x16
declare -A Q_STEPS=(
    [MiniGrid-Dynamic-Obstacles-5x5-v0]=100000
    [MiniGrid-Dynamic-Obstacles-Random-5x5-v0]=150000
    [MiniGrid-Dynamic-Obstacles-8x8-v0]=300000
    [MiniGrid-Dynamic-Obstacles-16x16-v0]=600000
)
declare -A PPO_STEPS=(
    [MiniGrid-Dynamic-Obstacles-5x5-v0]=100000
    [MiniGrid-Dynamic-Obstacles-Random-5x5-v0]=150000
    [MiniGrid-Dynamic-Obstacles-8x8-v0]=300000
    [MiniGrid-Dynamic-Obstacles-16x16-v0]=500000
)

ENVS=(
    MiniGrid-Dynamic-Obstacles-5x5-v0
    MiniGrid-Dynamic-Obstacles-Random-5x5-v0
    MiniGrid-Dynamic-Obstacles-8x8-v0
    MiniGrid-Dynamic-Obstacles-16x16-v0
)
SEEDS=(0 1 2)
ALGOS=(q ppo)

# 拼出所有任务
JOB_FILE=$(mktemp)
trap "rm -f $JOB_FILE" EXIT
for algo in "${ALGOS[@]}"; do
    for env in "${ENVS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            out="${RESULT_DIR}/${algo}__${env}__seed${seed}.npz"
            if [[ -f "$out" ]]; then
                echo "skip (exists): $out" >&2
                continue
            fi
            if [[ "$algo" == "q" ]]; then
                steps=${Q_STEPS[$env]}
            else
                steps=${PPO_STEPS[$env]}
            fi
            log="logs/${algo}__${env}__seed${seed}.log"
            echo "python run_experiment.py --algo $algo --env $env --seed $seed --steps $steps > $log 2>&1"
        done
    done
done > "$JOB_FILE"

n_jobs=$(wc -l < "$JOB_FILE")
echo "Running $n_jobs jobs with $N_PAR parallel slots..."
# xargs 简单的 N-way 并行
xargs -P "$N_PAR" -I {} bash -c '{}' < "$JOB_FILE"
echo "All done."
