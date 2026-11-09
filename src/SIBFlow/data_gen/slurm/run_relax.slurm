#!/bin/bash
#SBATCH --job-name=relax_structures     # Job name
#SBATCH --output=relax_job.log           # Stdout log file (%j is the job ID)
#SBATCH --error=relax_job.err            # Stderr log file
#SBATCH --nodes=1                       # Number of nodes
#SBATCH --ntasks=1                      # Total number of tasks
#SBATCH --cpus-per-task=72              # CPU cores allocated per task
#SBATCH --gres=gpu:4090D:6              # Request 6x 4090D GPUs
#SBATCH --exclusive                    # Use the node exclusively, including GPUs
#SBATCH --time=48:00:00                 # Wall-clock time limit (HH:MM:SS)
#SBATCH --partition=hpc                 # Partition name

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"
echo "Start time: $(date)"

# Partition and GPU flags above are examples; change them for your cluster.
# Activate the conda environment. Override CONDA_SH / CONDA_ENV if needed.
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-SIBFlow-nequip}"

cd "$(dirname "$0")"

# Run the relaxation script.
# Adjust --fmax and --steps as needed.
python relax_structures.py --fmax 0.02 --steps 1000

echo "End time: $(date)"
