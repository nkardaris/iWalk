#!/bin/bash

BASE_PATH='/media/rmt2/iwalk_y3/raw/'
VIDEO_PATH='/media/rmt2/iwalk_y3/videos'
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
python bagfile2video_inter_annot.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH

echo 'Extracting camera back - Depth'
echo '-----------------------------'
topic_name='/camera_back/aligned_depth_to_color/image_raw/compressedDepth'
#rm -r $b'/camera_back_depth'
mkdir -p $b'/camera_back_depth'
python bagfile2video_inter_depth.py -o $video_name -v 0 -t $topic_name -v_w 848 -v_h 480 -fps 30 $bag_name $SRT_PATH


#echo 'Extract Lasers'
#bag_name=$BASE_PATH'/nuc/'${i%.*}'.bag'
#echo $bag_name
#topic_name='/scan'
#csv_name=$b/${i%.*}_hokuyo
#python bagfile2laser.py -o $csv_name -t $topic_name -fps 40 $bag_name $SRT_PATH
#topic_name='/rp_scan'
#csv_name=$b/${i%.*}_rplidar
#python bagfile2laser.py -o $csv_name -t $topic_name -fps 12 $bag_name $SRT_PATH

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
