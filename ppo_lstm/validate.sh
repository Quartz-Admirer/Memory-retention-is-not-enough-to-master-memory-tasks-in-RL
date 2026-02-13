#!/bin/bash

cd "$(dirname "$0")"

prefixes=$(ls ../models/*.pt | sed 's|../models/||' | sed 's|_run_[0-9]*\.pt$||' | sort | uniq)
mkdir -p dataframes-cumulative/corridors/ppo-lstm
mkdir -p dataframes/ppo-lstm/success_rate
mkdir -p dataframes/ppo-lstm/mean_reward
mkdir -p plots

for prefix in $prefixes; do
    python validate_ppo_lstm.py \
        --name "$prefix" \
        --log_corridors \
        --episodes 100 \
        --batch \
        --model_name "ppo-lstm"

done
