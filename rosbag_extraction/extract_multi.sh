#!/bin/bash

BASE_PATH='/media/kinect/iwalk_data/backup'
VIDEO_PATH='/media/kinect/iwalk_data/videos_iwalk_cadcam_gymn'
mkdir -p $VIDEO_PATH

SRT_PATH=$1

i=`basename "$SRT_PATH"`
echo $i
b=$VIDEO_PATH/${i%.*}
echo $b
mkdir -p $b

echo 'Extract Camera1'
bag_name=$BASE_PATH'/nuc/'${i%.*}'.bag'
topic_name='/camera1/color/image_raw/compressed'
video_name=$b/${i%.*}_camera1
echo $bag_name
rm ${video_name}*
#python bagfile2video_inter.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH
python bagfile2video_inter_annot.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH
topic_name='/camera1/aligned_depth_to_color/image_raw/compressedDepth'
rm -r $b'/camera1_depth'
mkdir -p $b'/camera1_depth'
python bagfile2video_inter_depth.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH

echo 'Extract Lasers'
bag_name=$BASE_PATH'/nuc/'${i%.*}'.bag'
echo $bag_name
topic_name='/scan'
csv_name=$b/${i%.*}_hokuyo
python bagfile2laser.py -o $csv_name -t $topic_name -fps 40 $bag_name $SRT_PATH
topic_name='/rp_scan'
csv_name=$b/${i%.*}_rplidar
python bagfile2laser.py -o $csv_name -t $topic_name -fps 12 $bag_name $SRT_PATH

echo 'Extract Audio'
bag_name=$BASE_PATH'/nuc/'${i%.*}'.bag'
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
