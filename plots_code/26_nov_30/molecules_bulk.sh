#!/bin/bash

#SBATCH --job-name=molecules_bulk_loci
#SBATCH --account=def-maxwl_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=0-0:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ara199@sfu.ca

# Per-bp arrays for the 30 Nov "bulk deconvolved into single molecules" figures (bulk_loci.py): molecule_predict.py
# on the chr19 loci picked by bulk_loci_select.py, SMIF (R1a-S) seed 919, HCT116 and MCF-7 fibers. Separate from the
# sealed test (reports/Nov_30.md): it only reuses its trained model after scoring.
#   sbatch --job-name=<YYYY-MM-DD_NN_molecules_bulk_loci> plots_code/26_nov_30/molecules_bulk.sh
#   (from the repo root, after bulk_loci_select.py)

set -euo pipefail
cd /home/azr/projects/def-maxwl/azr/code/fiber_base
echo "Job started on $(date) on $(hostname)"
source /home/azr/projects/def-maxwl/azr/misc/menv/bin/activate

python -u molecule_predict.py \
  --run SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04 \
  --samples HCT116_200U MCF_7_200U \
  --targets /home/azr/projects/def-maxwl/azr/code/fiber_base/plots/26_nov_30/bulk/loci_bulk.bed --save_arrays 100

echo "Job finished on $(date)"
