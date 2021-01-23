#!/sbin/bash

OPENPOSE_PATH='/gpu-data/pkoutras/iwalk_data/openpose_gymn_camera1_cadcam_flipped'
OPENPOSE_DIR='/home/pkoutras/openpose/'
mkdir -p $OPENPOSE_PATH/videos/
mkdir -p $OPENPOSE_PATH/points/

for f in '/gpu-data/pkoutras/iwalk_data/videos_gymn_camera1_cadcam_flipped'/2019-09*.mp4; do
	#echo $f
	ii=`basename "$f"`
	#echo ${ii}
	echo '------------------------'
	out_video=${OPENPOSE_PATH}'/videos'/${ii%_camera1_audio_compr_flipped.*}
	out_points=${OPENPOSE_PATH}'/points'/${ii%_camera1_audio_compr_flipped.*}
	echo $out_video
	echo $out_points
	cd $OPENPOSE_DIR
	./build/examples/openpose/openpose.bin --video $f --write_json $out_points --write_video $out_video'_flipped.avi' --display 0 --tracking 0 --number_people_max 1 --hand --hand_render 1 --hand_scale_number 6 --hand_scale_range 0.4 --hand_tracking --num_gpu 4 --num_gpu_start 0;
done

cd /gpu-data/pkoutras/iwalk_data/
OPENPOSE_PATH='/gpu-data/pkoutras/iwalk_data/openpose_bath_camera1_cadcam_flipped'
OPENPOSE_DIR='/home/pkoutras/openpose/'
mkdir -p $OPENPOSE_PATH/videos/
mkdir -p $OPENPOSE_PATH/points/

for f in '/gpu-data/pkoutras/iwalk_data/videos_bath_camera1_cadcam_flipped'/2019-09*.mp4; do
	#echo $f
	ii=`basename "$f"`
	#echo ${ii}
	echo '------------------------'
	out_video=${OPENPOSE_PATH}'/videos'/${ii%_camera1_audio_compr_flipped.*}
	out_points=${OPENPOSE_PATH}'/points'/${ii%_camera1_audio_compr_flipped.*}
	echo $out_video
	echo $out_points
	cd $OPENPOSE_DIR
	./build/examples/openpose/openpose.bin --video $f --write_json $out_points --write_video $out_video'_flipped.avi' --display 0 --tracking 0 --number_people_max 1 --hand --hand_render 1 --hand_scale_number 6 --hand_scale_range 0.4 --hand_tracking --num_gpu 4 --num_gpu_start 0;
done