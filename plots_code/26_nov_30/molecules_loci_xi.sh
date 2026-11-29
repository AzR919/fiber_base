#!/bin/bash

#SBATCH --job-name=molecules_loci_xi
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

# Per-bp arrays for the 30 Nov X-inactivation locus figures (xi_loci.py): molecule_predict.py on the promoters picked
# by xi_figure.py (loci_xi.bed), R1a-S in its 3 seeds, fibers of the three XI cells. Separate from the sealed test
# (reports/Nov_30.md): it only reuses its trained models after scoring.
#   sbatch --job-name=<YYYY-MM-DD_NN_molecules_loci_xi> plots_code/26_nov_30/molecules_loci_xi.sh
#   (from the repo root, after xi_figure.py)

set -euo pipefail
cd /home/azr/projects/def-maxwl/azr/code/fiber_base
echo "Job started on $(date) on $(hostname)"
source /home/azr/projects/def-maxwl/azr/misc/menv/bin/activate

RUNS=(
  SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04         # R1a-S seed 919
  SEALED_R1A_seed2_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04   # seed 2
  SEALED_R1A_seed3_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04   # seed 3
)
for RUN in "${RUNS[@]}"; do
  python -u molecule_predict.py --run "$RUN" --samples HG008_3E4 GM25455_LCL HEK293T_200U \
    --targets /home/azr/projects/def-maxwl/azr/code/fiber_base/plots/26_nov_30/loci/loci_xi.bed --save_arrays 100
done

echo "Job finished on $(date)"
