#!/sbin/bash
VIDEO_PATH='/media/kinect/iwalk_data/videos_iwalk_cadcam_gymn'
ANNOT_PATH='/media/kinect/iwalk_data/annotation_files'
ANNOT_ELAN='gymn_cadcam_annotations_manual_elan'
ANNOT_SRT='gymn_cadcam_annotations_manual_srt'

mkdir -p $ANNOT_PATH/$ANNOT_SRT

for f in $ANNOT_PATH/$ANNOT_ELAN/*.eaf; do
	#echo $f
	ii=`basename "$f"`
	echo '------------------------'

	# Camera 1
	video=${VIDEO_PATH}/${ii%_camera1.*}/${ii%_camera1.*}'_camera1.mp4'
	srt_file=$ANNOT_PATH/$ANNOT_SRT/${ii%_camera1.*}'_camera1.srt'
	echo $f
	echo $video
	echo $srt_file
	python eaf_to_srt_video.py $f $video $srt_file 30

	# Camera 3
	video=${VIDEO_PATH}/${ii%_camera1.*}/${ii%_camera1.*}'_camera3_depth.mp4'
	srt_file=$ANNOT_PATH/$ANNOT_SRT/${ii%_camera1.*}'_camera3.srt'
	echo $f
	echo $video
	echo $srt_file
	python eaf_to_srt_video.py $f $video $srt_file 60

	# Hokuyo Laser
	laser_file=${VIDEO_PATH}/${ii%_camera1.*}/${ii%_camera1.*}'_hokuyo_ranges.csv'
	srt_file=$ANNOT_PATH/$ANNOT_SRT/${ii%_camera1.*}'_hokuyo.srt'
	echo $f
	echo $laser_file
	echo $srt_file
	python eaf_to_srt_laser.py $f $laser_file $srt_file 40
done

