#!/sbin/bash

SRT_PATH=/home/nikos/code/iWalk/rosbag_extraction/dummy_srts/
for r in $SRT_PATH/*.srt
do
        #echo $r
        bash extract_multi_y2.sh $r
done
