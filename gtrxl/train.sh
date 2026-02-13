python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_1_len_5_fixed   --env-json='{"num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'   --n-runs=10  --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_3_len_5_fixed   --env-json='{"num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'   --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_5_len_5_fixed   --env-json='{"num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'   --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_10_len_5_fixed  --env-json='{"num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":5,"min":1}}'  --n-runs=10 --total-steps=2500000

python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_1_len_10_fixed  --env-json='{"num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_3_len_10_fixed  --env-json='{"num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_5_len_10_fixed  --env-json='{"num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'   --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_10_len_10_fixed --env-json='{"num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"fixed","max":10,"min":1}}'  --n-runs=10 --total-steps=2500000

python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_1_len_5_uniform   --env-json='{"num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'  --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_3_len_5_uniform   --env-json='{"num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'  --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_5_len_5_uniform   --env-json='{"num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}'  --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_10_len_5_uniform  --env-json='{"num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":5,"min":2}}' --n-runs=10 --total-steps=2500000

python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_1_len_10_uniform  --env-json='{"num_corridors":1,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_3_len_10_uniform  --env-json='{"num_corridors":3,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --n-runs=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_5_len_10_uniform  --env-json='{"num_corridors":5,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}'  --n-run=10 --total-steps=2500000
python train.py --config=configs/endless_tmaze.yaml --run-id=gtrxl_cor_10_len_10_uniform --env-json='{"num_corridors":10,"penalty":-0.01,"goal_reward":1.0,"lengths":{"mode":"uniform","max":10,"min":2}}' --n-runs=10 --total-steps=2500000
