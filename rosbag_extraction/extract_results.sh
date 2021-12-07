#!/bin/bash

ROSBAG_PATH='/media/rmt2/iwalk_y3/raw/'
VIDEO_PATH='/media/rmt2/iwalk_y3/videos/'
mkdir -p $VIDEO_PATH

SRT_PATH='/home/nikos/code/iWalk/rosbag_extraction/dummy_srts/'

for srt in $SRT_PATH*'.srt'
do
base_name=`basename "$srt"`
rosbag=$ROSBAG_PATH/${base_name%.*}'.bag'
output_path=$VIDEO_PATH/${base_name%.*}
#echo $srt
#echo $rosbag
#echo $output_path
python extract_results.py $rosbag $output_path $srt
done
