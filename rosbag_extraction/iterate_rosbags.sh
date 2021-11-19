#!/sbin/bash

SRT_PATH=/home/nikos/code/iWalk/rosbag_extraction/dummy_srts/
for r in $SRT_PATH/*.srt
do
        #echo $r
        bash extract_multi_y3_with_action_res.sh $r
done
