#!/bin/bash -l
#SBATCH --ntasks=1
#SBATCH --mem=180g
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --mail-user=bapibasakfulia@gmail.com
#SBATCH --partition=GPU-AI
#SBATCH --nodelist=gpu2
#SBATCH --gres=gpu:3
#SBATCH --job-name="DRN_training"
#SBATCH --output=logs/training_verbose_job_A100_4GPU.log
#SBATCH --error=logs/training_verbose_job_A100_4GPU.err

folder="/home/bbapi/pickles/"
folder2="/home/bbapi/pickles/A100_test/"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
sleep 2

/home/bbapi/DRN-Run-II-Energy-Regression/EM-ID-and-reco/train $folder2 $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 300 --train_batch_size 300 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --n_epochs 200 --warm=/home/bbapi/pickles/A100_test/checkpoints_old_v2/model_checkpoint_DataParallel_62405_9ea6529295_bbapi.best.pth.tar
