#!/sbin/bash
OPENPOSE_PATH='/gpu-data/pkoutras/iwalk_data/openpose_bath_camera1_noHands'
OPENPOSE_DIR='/home/pkoutras/openpose/'

mkdir -p ${OPENPOSE_PATH}'/videos_mp4/'

for f in '/gpu-data/pkoutras/iwalk_data/audio_bath'/*.wav; do
	#echo $f
	ii=`basename "$f"`
	#echo ${ii}
	echo '------------------------'
	out_video=${OPENPOSE_PATH}'/videos'/${ii%_audiorecord.*}
	out_video2=${OPENPOSE_PATH}'/videos_mp4'/${ii%_audiorecord.*}
	echo $out_video
	echo $out_video2
	echo ${f}
	ffmpeg -i $out_video'.avi' -i $f -c:v libx264 $out_video2'.mp4'
done

