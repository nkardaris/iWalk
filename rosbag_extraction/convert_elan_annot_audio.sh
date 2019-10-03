#!/sbin/bash
VIDEO_PATH='/media/kinect/iwalk_data/videos_iwalk_cadcam_bath'
ANNOT_PATH='/media/kinect/iwalk_data/annotation_files'
ANNOT_ELAN='bath_cadcam_annotations_manual_elan'
ANNOT_SRT='bath_cadcam_annotations_manual_srt'

mkdir -p $ANNOT_PATH/$ANNOT_SRT

for f in $ANNOT_PATH/$ANNOT_ELAN/*.eaf; do
	#echo $f
	ii=`basename "$f"`
	echo '------------------------'

	# Hokuyo Laser
	audio_file='dump'
	srt_file=$ANNOT_PATH/$ANNOT_SRT/${ii%'_camera1.'*}'_audio.srt'
	echo $f
	echo $laser_file
	echo $srt_file
	python eaf_to_srt_audio.py $f $audio_file $srt_file 48000
done

