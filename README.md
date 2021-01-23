# This is the action recogntition repository for the iWalk project

This branch will contain the *compressed* code base.

## 1. Data preprocessing
Rosbag extraction: extract_multi_y2.sh (calls bagfile2video_inter_annot.py, bagfile2video_inter_depth.py)  
Annotation conversion: convert_elan_annot_y2.sh (calls eaf_to_srt_video_y2.py)  

## 2. Pose estimation
Create flipped videos; they will be used for training: create_videos_flipped_y2.sh  
Run openpose: run_openpose.py  

## 3. Create 3D skeleton
parse_and_merge_jsons.py  
parse_and_merge_jsons_flipped.py  

## 4. Prepare LSTM stuff
run_matlab_y2.m (runs runOnlineExperiment.m)  
- Housekeeping for leave-one-out experiments  
- Skeleton features extraction   

## 5. Run LSTM training/testing
run_lstm.sh  
run_lstm_test.sh  
Afterwards, you need to run matlab again compute results  
