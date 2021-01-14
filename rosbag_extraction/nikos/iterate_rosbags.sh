#!/sbin/bash

ROSBAG_PATH=/media/rmt1/iwalk/rosbags/
for r in $ROSBAG_PATH/*
do
        #echo $r
        bash extract_multi_y2.sh $r
done
