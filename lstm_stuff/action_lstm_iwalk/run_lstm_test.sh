#!/bin/bash

train_path='/home/pkoutras/iwalk/iwalk_exper/body3d_par_gest/iwalk_exper_body3d_par_gest/iwalk_db/training/'
#train_path='/home/pkoutras/iwalk/iwalk_exper/body3d_norm_gest/iwalk_exper_body3d_norm_gest/iwalk_db/training/'
model_path='/home/pkoutras/iwalk/iwalk_exper/body3d_norm_gest/iwalk_exper_body3d_norm_gest/iwalk_db/training/test_norm1/'

for i in $train_path'/test'*; do
    echo $i
    python main_test.py -i $i -o $i -c 5 -t $model_path'checkpoint_max_late.pth'
done
#matlab < run_matlab.m
