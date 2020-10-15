#!/bin/bash

rm configs/iSupport*.txt

python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect1/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "AudioGest_legs" configs/iSupport_cadcam_AudioGest_legs_list.txt
python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect1/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "guided_Legs" configs/iSupport_cadcam_guided_Legs_list.txt
python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect1/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "Background_Legs" configs/iSupport_cadcam_Background_Legs_list.txt
cat configs/iSupport_cadcam_AudioGest_legs_list.txt configs/iSupport_cadcam_guided_Legs_list.txt configs/iSupport_cadcam_Background_Legs_list.txt > configs/iSupport_cadcam_Legs_list.txt

python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect3/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "AudioGest_back" configs/iSupport_cadcam_AudioGest_back_list.txt
python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect3/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "guided_Back" configs/iSupport_cadcam_guided_Back_list.txt
python acquisition_training_bridge.py /media/iSupport/isupport_cadcam/kinect3/Rosbags/ /media/iSupport/isupport_cadcam/Annotations/ "Background_Front" configs/iSupport_cadcam_Background_Front_list.txt
cat configs/iSupport_cadcam_AudioGest_back_list.txt configs/iSupport_cadcam_guided_Back_list.txt configs/iSupport_cadcam_Background_Front_list.txt > configs/iSupport_cadcam_Back_list.txt
