
ROOT_PATH=/media/rmt2/iwalk/videos_iwalk_cadcam_gymn/
for $path in $ROOT_PATH/*
do
echo $path
#i=`basename "$SRT_PATH"`
#echo $i
#b=$VIDEO_PATH/${i%.*}


cd $path
ls
done
