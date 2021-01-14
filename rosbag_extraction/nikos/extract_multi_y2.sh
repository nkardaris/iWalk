#!/bin/bash

BASE_PATH='/media/rmt1/iwalk/rosbags'
VIDEO_PATH='/media/rmt1/iwalk/videos'
mkdir -p $VIDEO_PATH

ROSBAG_FULL_PATH=$1

i=`basename "$ROSBAG_FULL_PATH"`
echo $i
b=$VIDEO_PATH/${i%.*}
echo $b
mkdir -p $b

echo 'Extract Camera1'
bag_name=$BASE_PATH'/'${i%.*}'.bag'
topic_name='/camera_back/color/image_raw/compressed'
video_name=$b/${i%.*}_camera1
echo $bag_name
echo $video_name
echo $topic_name
rm ${video_name}*
exit 1
python bagfile2video_inter.py -o $video_name -v 0 -t $topic_name -v_w 640 -v_h 480 -fps 30 $bag_name
#python bagfile2video_inter_annot.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH
topic_name='/camera_back/aligned_depth_to_color/image_raw/compressedDepth'
rm -r $b'/camera1_depth'
mkdir -p $b'/camera1_depth'
python bagfile2video_inter_depth.py -o $video_name -v 0 -t $topic_name -v_w 640 -v_h 480 -fps 30 $bag_name


echo 'Extract Audio'
bag_name=$BASE_PATH'.bag'
echo $bag_name
audio_name=$b/${i%.*}_audiorecord
audio_topic='/audiorecord'
python rosbag2raw.py $bag_name $audio_topic $audio_name $SRT_PATH

rm $b/${i%.*}_camera1_audio.mp4
ffmpeg -i $b/${i%.*}_camera1.mp4 -i $b/${i%.*}_audiorecord.wav -vcodec copy $b/${i%.*}_camera1_audio.mp4 </dev/null
rm $b/${i%.*}_camera1_audio_compr.mp4
ffmpeg -i $b/${i%.*}_camera1_audio.mp4 -c:v libx264 -vf "transpose=1" $b/${i%.*}_camera1_audio_compr.mp4 </dev/null

echo 'Extract Camera3'
bag_name=$BASE_PATH'/jetson2/'${i%.*}'.bag'
topic_name='/camera3/depth/image_rect_raw/compressedDepth'
video_name=$b/${i%.*}_camera3
echo $bag_name
rm ${video_name}*
rm -r $b'/camera3_depth'
mkdir -p $b'/camera3_depth'
python bagfile2video_inter_depth.py -o $video_name -v 0 -t $topic_name -v_w 640 -v_h 360 -fps 60 $bag_name $SRT_PATH
rm $b/${i%.*}_camera3_depth_audio.mp4
ffmpeg -i $b/${i%.*}_camera3_depth.mp4 -i $b/${i%.*}_audiorecord.wav -vcodec copy $b/${i%.*}_camera3_depth_audio.mp4 </dev/null

echo 'VIDEO PROCESSING ENDED'
