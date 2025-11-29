#!/bin/bash -l
#SBATCH --ntasks=1
#SBATCH --mem=100g
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --mail-user=bapibasakfulia@gmail.com
#SBATCH -p gpu
#SBATCH --gres=gpu:2
#SBATCH --job-name="DRN_training"
#SBATCH --partition=gpu

#folder="/home/bbapi/test"
folder="/home/bbapi/pickles/"

#v2->trueE, no semi
#v1->semi_dscb, loss fun= dscb

#export PYTHONUNBUFFERED=1
#module load ohpc
#module load iiser/apps/cuda/11.4
#module load cmake/3.14.3
#module swap gnu8 cdac/compiler/gcc/10.2.0
#module load python/3.9.8
# module load iiser/apps/cuda/11.4

# module load cdac/spack/0.17
# source /home/apps/spack/share/spack/setup-env.sh
# spack load python@3.8.2
# source /home/apps/iiser/pytorch-venv/bin/activate
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
sleep 2

export CUDA_VISIBLE_DEVICES=0,1,2,3

#module load cdac/compiler/gcc/10.2.0
#module spider graphviz
#source activate torch1.8
#cd /home/bbapi/AtoGG_merged/PickleMaker/ 
#./MypreparePickles_EE 1 1 1 &>> $folder/training.log

#/home/bbapi/AtoGG_merged/DRN_AtoGG/train $folder $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 4 --out_layers 2  --agg_layers 3 --valid_batch_size 300 --train_batch_size 300  --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --n_epochs 200 &>> $folder/training.log
/home/bbapi/DRN-Run-II-Energy-Regression/EM-ID-and-reco/train $folder $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 90 --train_batch_size 90 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --acc_rate 6  --n_epochs 10 --warm /home/bbapi/pickles/checkpoints/model_checkpoint_DataParallel_62405_d458b7fa05_bbapi.best.pth.tar &>> $folder/training_verbose_job.log

#path to DRN/train outfolder folder_with_pickles  --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 4 --out_layers 2  --agg_layers 3 --valid_batch_size 300 --train_batch_size 300  --lr_sched Const --max_lr 0.0001 --pool max --ES yes --hidden_dim 64 --n_epochs 200 &>> outfolder/training.log

#To predict add a "--predict_only" argument
