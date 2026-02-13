python rllib_models/train-unified.py --env-backend color_cube --model ffm --nrun 10 --cc-num-cubes 3 --cc-grid-size 5 --cc-num-subepisodes 3 --cc-teleport-chance 0.25 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 150
python rllib_models/train-unified.py --env-backend color_cube --model ffm --nrun 10 --cc-num-cubes 1 --cc-grid-size 3 --cc-num-subepisodes 1 --cc-teleport-chance 0.0 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 10

python rllib_models/train-unified.py --env-backend color_cube --model mlp --nrun 10 --cc-num-cubes 3 --cc-grid-size 5 --cc-num-subepisodes 3 --cc-teleport-chance 0.25 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 150
python rllib_models/train-unified.py --env-backend color_cube --model mlp --nrun 10 --cc-num-cubes 1 --cc-grid-size 3 --cc-num-subepisodes 1 --cc-teleport-chance 0.0 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 10

python rllib_models/train-unified.py --env-backend color_cube --model lstm --h 128 --layers 1 --nrun 10 --cc-num-cubes 3 --cc-grid-size 5 --cc-num-subepisodes 3 --cc-teleport-chance 0.25 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 150
python rllib_models/train-unified.py --env-backend color_cube --model lstm --h 128 --layers 1 --nrun 10 --cc-num-cubes 1 --cc-grid-size 3 --cc-num-subepisodes 1 --cc-teleport-chance 0.0 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 10

python rllib_models/train-unified.py --env-backend color_cube --model shm --nrun 10 --cc-num-cubes 3 --cc-grid-size 5 --cc-num-subepisodes 3 --cc-teleport-chance 0.25 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 150
python rllib_models/train-unified.py --env-backend color_cube --model shm --nrun 10 --cc-num-cubes 1 --cc-grid-size 3 --cc-num-subepisodes 1 --cc-teleport-chance 0.0 --cc-distance-penalty -0.02 --cc-not-pick-penalty -0.1 --cc-max-steps 10
