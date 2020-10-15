#!/bin/bash

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body3d_gest/Mobot_exper_body3d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main_attention.py -i $i -o $i
done

for i in $train_path'/test'*; do
    echo $i
    python main_weighted.py -i $i -o $i
done

for i in $train_path'/test'*; do
    echo $i
    python main_last_hidden.py -i $i -o $i
done
