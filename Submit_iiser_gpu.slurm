#!/bin/bash -l
#SBATCH --ntasks=1
#SBATCH --mem=180g
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --mail-user=bapibasakfulia@gmail.com
#SBATCH --partition=iiser_gpu
#SBATCH --qos=iiserq
#SBATCH --gres=gpu:6
#SBATCH --job-name="DRN_training"
#SBATCH --output=$folder2/training_verbose_job_iiser_gpu.log
#SBATCH --error=$folder2/training_verbose_job_iiser_gpu.err

folder="/home/bbapi/pickles/"
folder2="/home/bbapi/pickles/iiser_gpu/"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

/home/bbapi/DRN-Run-II-Energy-Regression/EM-ID-and-reco/train $folder2 $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 1000 --train_batch_size 1000 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --n_epochs 200 --warm=/home/bbapi/pickles/A100_test/checkpoints_old_v2/model_checkpoint_DataParallel_62405_9ea6529295_bbapi.best.pth.tar
