#!/bin/bash

# Exit if any command fails
set -e

# Activate conda environment
echo "Activating conda environment 'daily_sca'..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate daily_sca

# Path to your Python script and config
SCRIPT_PATH="./main_new.py"
CONFIG_PATH="./config.json"

echo "Running the daily SCA script..."
python "$SCRIPT_PATH" "$CONFIG_PATH"

echo "Done DK."

