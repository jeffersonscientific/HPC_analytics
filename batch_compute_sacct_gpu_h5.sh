#!/bin/bash
#
#SBATCH --job-name=sacct_gpu_h5
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8g
#SBATCH --time=14:00:00
#SBATCH --output=sacct_gpu_h5_%j.out
#
# sbatch batch_compute_sacct_gpu_h5.sh            # from HPC_analytics/
#
module purge
module use $HOME/local/modulefiles
module load py-sherlock/3.12.1
#
# if submitted from an sh_dev session, these are inherited and conflict with this job's settings
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU
#
cd $HOME/Codes/sdss_hpc_analytics/HPC_analytics
python3 compute_sacct_gpu_h5.py --partition=serc --report_len_days=180 --n_cpu=$SLURM_CPUS_PER_TASK
