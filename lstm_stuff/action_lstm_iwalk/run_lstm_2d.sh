#!/bin/bash

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body2d_nonorm/Mobot_exper_body2d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main2.py -i $i -o $i -d 28
done

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body2d_norm/Mobot_exper_body2d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main2.py -i $i -o $i -d 26
done

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body2d_std/Mobot_exper_body2d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main2.py -i $i -o $i -d 28
done

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body2d_deltas/Mobot_exper_body2d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main2.py -i $i -o $i -d 52
done

train_path='/home/pkoutras/Desktop/mobot_icip19/mobot_exper/body2d_ddeltas/Mobot_exper_body2d/mobot_db/training'

for i in $train_path'/test'*; do
    echo $i
    python main2.py -i $i -o $i -d 78
done