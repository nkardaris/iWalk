#!/bin/bash

BASE_PATH='/media/rmt2/iwalk_y3/raw/'
VIDEO_PATH='/media/rmt2/iwalk_temp_extraction/'
mkdir -p $VIDEO_PATH

SRT_PATH=$1

i=`basename "$SRT_PATH"`
echo $i
b=$VIDEO_PATH/${i%.*}
echo $b
mkdir -p $b

echo 'Extracting camera back - RGB'
echo '-----------------------------'
bag_name=$BASE_PATH${i%.*}'.bag'
topic_name='/camera_back/color/image_raw/compressed'
video_name=$b/${i%.*}_cameraback
#rm ${video_name}*
#python bagfile2video_inter.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH
python bagfile2video_with_action_result.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH


echo 'Extract Audio'
echo '-----------------------------'
bag_name=$BASE_PATH${i%.*}'.bag'
echo $bag_name
audio_name=$b/${i%.*}_audiorecord
audio_topic='/audiorecord'
python rosbag2raw.py $bag_name $audio_topic $audio_name $SRT_PATH



rm $b/${i%.*}_cameraback_audio.mp4
ffmpeg -i $b/${i%.*}_cameraback.mp4 -i $b/${i%.*}_audiorecord.wav -vcodec copy $b/${i%.*}_cameraback_audio.mp4 </dev/null
rm $b/${i%.*}_cameraback_audio_compr.mp4
ffmpeg -i $b/${i%.*}_cameraback_audio.mp4 -c:v libx264 -vf "transpose=2" $b/${i%.*}_cameraback_audio_compr.mp4 </dev/null

exit 1

echo 'VIDEO PROCESSING ENDED'
