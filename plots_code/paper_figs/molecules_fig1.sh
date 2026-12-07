#!/bin/bash

#SBATCH --job-name=molecules_fig1
#SBATCH --account=def-maxwl_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=0-0:20:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ara199@sfu.ca

# Per-bp arrays for Figure 1 (mixture version, plots_code/paper_figs/fig1.py): molecule_predict.py on the chr19
# windows picked by fig1_locus_select.py (both cells marked, in different places), SMIF-mix (R1a-S) seed 919, HCT116
# and MCF-7 fibers. Separate from the sealed test: it only reuses its trained model after scoring.
#   sbatch --job-name=<YYYY-MM-DD_NN_molecules_fig1> plots_code/paper_figs/molecules_fig1.sh
#   (from the repo root, after fig1_locus_select.py; targets: plots/paper_figs/fig1_loci_pick.bed)

set -euo pipefail
cd /home/azr/projects/def-maxwl/azr/code/fiber_base
echo "Job started on $(date) on $(hostname)"
source /home/azr/projects/def-maxwl/azr/misc/menv/bin/activate

python -u molecule_predict.py \
  --run SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04 \
  --samples HCT116_200U MCF_7_200U \
  --targets /home/azr/projects/def-maxwl/azr/code/fiber_base/plots/paper_figs/fig1_loci_pick.bed --save_arrays 100

echo "Job finished on $(date)"
