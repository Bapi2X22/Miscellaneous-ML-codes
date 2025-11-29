#!/bin/bash

folder="/home/bbapi/pickles/"
folder2="/home/bbapi/pickles/A100_test/predictions_good_data"

export CUDA_VISIBLE_DEVICES=0

/home/bbapi/DRN_AtoGG/train $folder2 $folder --nosemi --idx_name all --target trueE --in_layers 3 --mp_layers 2 --out_layers 2 --agg_layers 2 --valid_batch_size 100 --train_batch_size 100 --lr_sched Const --max_lr 0.0001 --pool max --ES no --hidden_dim 64 --predict_only &>> $folder2/predictions_A100_data_good_nosemi.log &

