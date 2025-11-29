#!/bin/bash

folder="/home/bbapi/pickles"
folder2="/home/bbapi/pickles/A100_test/SemiParam"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5

/home/bbapi/DRN_AtoGG/train $folder2 $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 900 --train_batch_size 900 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --n_epochs 200 &>> $folder2/training_semi.log &
