#!/sbin/bash


#python run_openpose.py video_list_all_y2_symi /ssd_data/nikos/iWalk/openpose_jsons/ -o /ssd_data/nikos/iWalk/videos_with_points/ --openpose_bin /home/nick/code/openpose/build/examples/openpose/openpose.bin --openpose_dir /home/nick/code/openpose/
python run_openpose.py video_list_all_y2_flipped_symi /ssd_data/nikos/iWalk/openpose_jsons_flipped/ -o /ssd_data/nikos/iWalk/videos_with_points_flipped/ --openpose_bin /home/nick/code/openpose/build/examples/openpose/openpose.bin --openpose_dir /home/nick/code/openpose/
