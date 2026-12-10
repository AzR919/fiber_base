#!/bin/bash

#SBATCH --job-name=molecules_examples
#SBATCH --account=def-maxwl_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=0-1:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ara199@sfu.ca

# Dec 11 slides, example section: per-bp arrays of every compared model at the same chr19 example loci (the paper's
# Figure 1 picks + the 30 Nov bulk loci; plots_code/26_dec_11/examples_loci.bed), HCT116 and MCF-7 fibers, so single
# reads can be compared across models. Seed 919 of each model. Reuses the sealed models after scoring.
#   sbatch --job-name=<YYYY-MM-DD_NN_molecules_examples> plots_code/26_dec_11/molecules_examples.sh

set -euo pipefail
cd /home/azr/projects/def-maxwl/azr/code/fiber_base
echo "Job started on $(date) on $(hostname)"
source /home/azr/projects/def-maxwl/azr/misc/menv/bin/activate
T=/home/azr/projects/def-maxwl/azr/code/fiber_base/plots_code/26_dec_11/examples_loci.bed

for RUN in \
    SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04 \
    SEALED_PAIR_data39_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04 \
    ABL_V1_data24_dev_loo_Panc1_200U_model16_uct_mid_8A_no_fire_msp_train04 \
    SEALED_MLP_data38_mix_bal_HCT116_MCF_7_200U_model22_mlp_handcrafted_train04 \
    SEALED_RULES_data38_mix_bal_HCT116_MCF_7_200U_model24_rules_train05; do
  echo "== $RUN $(date)"
  python -u molecule_predict.py --run "$RUN" --samples HCT116_200U MCF_7_200U --targets "$T" --save_arrays 100
done
echo "Job finished on $(date)"
