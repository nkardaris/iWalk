#!/bin/bash

#train_path='/home/pkoutras/iwalk/iwalk_exper/body3d_norm_noLow/iwalk_exper_body3d_norm_noLow/iwalk_db/training/'
train_path='/home/pkoutras/iwalk/iwalk_exper/body3d_norm_gest/iwalk_exper_body3d_norm_gest/iwalk_db/training/'

for i in $train_path'/test'*; do
    echo $i
    python main_attention.py -i $i -o $i
done
#matlab < run_matlab.m
