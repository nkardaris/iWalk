#!/usr/share/python3

import sys
import cv2
import os

# commented out, doesn't seem to be needed
#import code

#import rosbag
#from cv_bridge import CvBridge, CvBridgeError
import argparse
import yaml
from math import ceil # also not needed: sqrt, pi, exp
import numpy as np
import scipy.io

def post_process_video(bagfile, annotation_file, topic, output, visualize, decim_f, stride, crop):
    
    # Configure output video and annotation file (if applies)
    (rosbag_path, rosbag_fileName) = os.path.split(bagfile)
    (rosbag_fileBaseName, rosbag_ext) = os.path.splitext(rosbag_fileName)
    if output:
        if not os.path.isdir(output):
            os.mkdir(output)
        output_path = os.path.join(output, rosbag_fileBaseName)
    else:
        output_path = os.path.join(rosbag_path, rosbag_fileBaseName)
    if not os.path.isdir(output_path):
        os.mkdir(output_path)
    output_annotations = os.path.join(output_path, rosbag_fileBaseName + '.txt')
    output_video = os.path.join(output_path, rosbag_fileBaseName + '.avi')

    print(output_path, output_annotations, output_video)

    # map annotations timestamps --> frame numbers
    with open(annotation_file, "r") as anot_file:
        annotations = [line.strip('\n') for line in open(annotation_file, "r").readlines()]
        annotations = [line.split(" ") for line in annotations if line]
        start_times = [float(annotations[i][0]) for i in xrange(len(annotations))]
        end_times = [float(annotations[i][1]) for i in xrange(len(annotations))]
        labels = [annotations[i][2] for i in xrange(len(annotations))]

    # Write annotations
    with open(output_annotations, "w") as a:
        for l in xrange(len(labels)):
            a.write("%d %d %s\n" % (start_times[l], end_times[l], labels[l]))


    if visualize:
        cv2.namedWindow("Kinect - RGB", 1)
    
    print("Start Processing the video")
    # Start Processing the bagfile
    print(topic)
    output_file = os.path.join(output_path, "video_decim.mp4")
    video_writer = cv2.VideoWriter()
    cap = cv2.VideoCapture(bagfile)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(length)
    image_list = []  # initialize frame buffer
    actual_frame_counter = 0
    frame_counter = 0
    while(cap.isOpened()):
        ret, cv_image = cap.read()
        if ret==False:
            break
        #print frame_counter, stride, frame_counter % stride
        actual_frame_counter += 1
        if (stride>1) and ((actual_frame_counter-1) % stride != 0):
            continue
        #print actual_frame_counter
        crop_img = cv_image[crop[1]:crop[1]+crop[3]+1,crop[0]:crop[0]+crop[2]+1]
        cv_image = crop_img
           
        # Decimation
        if decim_f > 1:
            size = (int(ceil(cv_image.shape[1] / 2)), int(ceil(cv_image.shape[0] / 2)))
            cv_image = cv2.pyrDown(cv_image, dstsize=size)
            if decim_f > 2:
                size = (int(ceil(cv_image.shape[1] / 2)), int(ceil(cv_image.shape[0] / 2)))
                cv_image = cv2.pyrDown(cv_image, dstsize=size)
                if decim_f > 4:
                    size = (int(ceil(cv_image.shape[1] / 2)), int(ceil(cv_image.shape[0] / 2)))
                    cv_image = cv2.pyrDown(cv_image, dstsize=size)
                    if decim_f > 8:
                        size = (int(ceil(cv_image.shape[1] / 2)), int(ceil(cv_image.shape[0] / 2)))
                        cv_image = cv2.pyrDown(cv_image, dstsize=size)

        #cv2.imwrite(output_file, cv_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        if frame_counter==0:
            height, width = cv_image.shape[:2]
            fps = 15
            retval = video_writer.open(output_file, cv2.VideoWriter_fourcc('m','p','4','v'), fps, (width,height))
  

        video_writer.write(cv_image)
        frame_counter += 1
        #is_annotated = [actual_frame_counter > start_frames[i] and actual_frame_counter < end_frames[i] for i in
        #                xrange(len(start_frames))]
        # print frame_counter, any(is_annotated)

        # code.interact(local=locals())
        if visualize:
            #if any(is_annotated):
            #    ind = [i for i in xrange(len(is_annotated)) if is_annotated[i]][0]
            #    cv2.putText(cv_image, str(ind + 1) + '. ' + labels[ind], (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 1,
            #                (255, 50, 50), 2, cv2.CV_AA)
            cv2.imshow("Kinect - RGB", cv_image)
            key = cv2.waitKey(25)
            if key == 1048689 or key == 1179729:
                break

    cap.release()
    video_writer.release()
    #video_writer.release()
    if visualize:
        cv2.destroyAllWindows()

# Driver code

def main(args):
    parser = argparse.ArgumentParser(
        description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('annotation_file', metavar='text_file.txt', help='an annotation file')
    parser.add_argument('--decimation', '-d', default=1, type=int, choices=[1, 2, 4, 8, 16], help='decimation factor')
    parser.add_argument('--stride', '-s', default=1, type=int,
                        help='frame stride: e.g. if frame stride=3, frames 0, 3, 6, ... are kept')
    parser.add_argument('--topic', '-t', default="/camera/rgb/image_color",
                        help='the ROS topic to read from')
    parser.add_argument('--output', '-o', default=False, type=str,
                        help='video file where kinect frames will be saved')
    parser.add_argument('--visualize', '-v', default=0, type=int, choices=[0, 1],
                        help='show video')
    parser.add_argument('-c','--crop', default=[0,1080,0,1920], nargs='+', type=int, help='Crop Sizes')

    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    annotation_file = args.annotation_file
    topic = args.topic
    output = args.output
    visualize = args.visualize
    decim_f = args.decimation
    stride = args.stride
    crop = args.crop

    # print bagfile, annotation_file, topic, output, visualize

    # Execute logic
    post_process_video(bagfile, annotation_file, topic, output, visualize, decim_f, stride, crop);

    
if __name__ == '__main__':
    main(sys.argv)
