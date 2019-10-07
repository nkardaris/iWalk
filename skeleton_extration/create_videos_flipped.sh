#!/sbin/bash

FLIPPED_PATH='/gpu-data/pkoutras/iwalk_data/videos_gymn_camera1_cadcam_flipped'
mkdir -p $FLIPPED_PATH

for f in '/gpu-data/pkoutras/iwalk_data/videos_gymn_camera1_cadcam'/2019-09*.mp4; do
	#echo $f
	ii=`basename "$f"`
	#echo ${ii}
	echo '------------------------'
	out_video=${FLIPPED_PATH}/${ii%.*}
	echo $out_video
	ffmpeg -i $f -vf hflip -c:v libx264 $out_video'_flipped.mp4'
done

FLIPPED_PATH='/gpu-data/pkoutras/iwalk_data/videos_bath_camera1_cadcam_flipped'
mkdir -p $FLIPPED_PATH

for f in '/gpu-data/pkoutras/iwalk_data/videos_bath_camera1_cadcam'/2019-09*.mp4; do
	#echo $f
	ii=`basename "$f"`
	#echo ${ii}
	echo '------------------------'
	out_video=${FLIPPED_PATH}/${ii%.*}
	echo $out_video
	ffmpeg -i $f -vf hflip -c:v libx264 $out_video'_flipped.mp4'
done
