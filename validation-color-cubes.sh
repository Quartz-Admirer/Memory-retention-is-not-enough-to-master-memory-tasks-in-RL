#!/bin/bash

# This script runs batch validation for all color cube models.
# It iterates through each model type subdirectory in the results folder
# and calls the evaluation script.

BASE_RESULTS_DIR="results/color_cube"
EVAL_SCRIPT="rllib_models/evaluate_colorcube.py"

# --- FFM ---
echo "--- Starting Validation for FFM model ---"
python $EVAL_SCRIPT --base_dir $BASE_RESULTS_DIR/ffm/
echo "--- FFM Validation Complete ---"
echo ""

# --- LSTM ---
echo "--- Starting Validation for LSTM model ---"
python $EVAL_SCRIPT --base_dir $BASE_RESULTS_DIR/lstm/
echo "--- LSTM Validation Complete ---"
echo ""

# --- MLP ---
echo "--- Starting Validation for MLP model ---"
python $EVAL_SCRIPT --base_dir $BASE_RESULTS_DIR/mlp/
echo "--- MLP Validation Complete ---"
echo ""

# --- SHM ---
echo "--- Starting Validation for SHM model ---"
python $EVAL_SCRIPT --base_dir $BASE_RESULTS_DIR/shm/
echo "--- SHM Validation Complete ---"
echo ""
