#!/usr/bin/env bash
set -euo pipefail

# Simple sequential python commands (like train.sh)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# You can tweak these if needed:
EPISODES=100
GAMMA=0.99
MODEL_NAME=gtrxl
MODELS_DIR="${SCRIPT_DIR}/models"

python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_1_len_5_fixed_run_*.nn   --env_config='{"name":"gtrxl_cor_1_len_5_fixed","num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'    --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_3_len_5_fixed_run_*.nn   --env_config='{"name":"gtrxl_cor_3_len_5_fixed","num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'    --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_5_len_5_fixed_run_*.nn   --env_config='{"name":"gtrxl_cor_5_len_5_fixed","num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'    --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_10_len_5_fixed_run_*.nn  --env_config='{"name":"gtrxl_cor_10_len_5_fixed","num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}

python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_1_len_10_fixed_run_*.nn  --env_config='{"name":"gtrxl_cor_1_len_10_fixed","num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_3_len_10_fixed_run_*.nn  --env_config='{"name":"gtrxl_cor_3_len_10_fixed","num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_5_len_10_fixed_run_*.nn  --env_config='{"name":"gtrxl_cor_5_len_10_fixed","num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_10_len_10_fixed_run_*.nn --env_config='{"name":"gtrxl_cor_10_len_10_fixed","num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'  --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}

python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_1_len_5_uniform_run_*.nn   --env_config='{"name":"gtrxl_cor_1_len_5_uniform","num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_3_len_5_uniform_run_*.nn   --env_config='{"name":"gtrxl_cor_3_len_5_uniform","num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_5_len_5_uniform_run_*.nn   --env_config='{"name":"gtrxl_cor_5_len_5_uniform","num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'   --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_10_len_5_uniform_run_*.nn  --env_config='{"name":"gtrxl_cor_10_len_5_uniform","num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'  --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}

python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_1_len_10_uniform_run_*.nn  --env_config='{"name":"gtrxl_cor_1_len_10_uniform","num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_3_len_10_uniform_run_*.nn  --env_config='{"name":"gtrxl_cor_3_len_10_uniform","num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_5_len_10_uniform_run_*.nn  --env_config='{"name":"gtrxl_cor_5_len_10_uniform","num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}
python "${SCRIPT_DIR}/validate_models.py" --batch --paths ${MODELS_DIR}/gtrxl_cor_10_len_10_uniform_run_*.nn --env_config='{"name":"gtrxl_cor_10_len_10_uniform","num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}' --episodes=${EPISODES} --gamma=${GAMMA} --model_name=${MODEL_NAME}



