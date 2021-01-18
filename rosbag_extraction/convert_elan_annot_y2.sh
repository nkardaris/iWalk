#!/sbin/bash
VIDEO_PATH='/media/rmt1/iwalk/videos'
ANNOT_PATH='/media/rmt1/iwalk/annotation/'
ANNOT_ELAN='video_elan/carers'
ANNOT_SRT='video_srt/carers'

mkdir -p $ANNOT_PATH/$ANNOT_SRT

for f in $ANNOT_PATH/$ANNOT_ELAN/*.eaf; do
	#echo $f
	ii=`basename "$f"`
	echo '------------------------'

	# Camera 1
	video=${VIDEO_PATH}/${ii%.*}/${ii%.*}'_cameraback_audio_compr.mp4'
	srt_file=$ANNOT_PATH/$ANNOT_SRT/${ii%.*}'_cameraback_audio_compr.srt'
	echo $f
	echo $video
	echo $srt_file
	python eaf_to_srt_video_y2.py $f $video $srt_file 30

done

