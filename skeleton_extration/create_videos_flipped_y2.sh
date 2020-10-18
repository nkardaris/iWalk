#!/sbin/bash

FLIPPED_PATH='/ssd_data/nikos/iWalk/videos_flipped'
mkdir -p $FLIPPED_PATH

for f in '/ssd_data/nikos/iWalk/videos'/validation_2020-0*.mp4; do
	echo $f
	ii=`basename "$f"`
	#echo ${ii}
	out_video=${FLIPPED_PATH}/${ii%.*}
	echo $out_video
	ffmpeg -i $f -vf hflip -c:v libx264 $out_video'_flipped.mp4'
	echo '------------------------'
done

