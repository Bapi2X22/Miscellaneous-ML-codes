#!/bin/bash

folder="/home/bbapi/pickles/"
folder2="/home/bbapi/pickles/A100_test/"

export CUDA_VISIBLE_DEVICES=0,1,2,3

/home/bbapi/DRN-Run-II-Energy-Regression/EM-ID-and-reco/train $folder2 $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 500 --train_batch_size 500 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --n_epochs 200 --warm=/home/bbapi/pickles/A100_test/checkpoints_old_v2/model_checkpoint_DataParallel_62405_9ea6529295_bbapi.best.pth.tar &>> $folder2/training_verbose_job_A100_4GPU.log &
