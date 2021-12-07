import sys
import cv2
import os
import code
import rosbag
from cv_bridge import CvBridge, CvBridgeError
import argparse
import yaml
import numpy as np
import pickle
from rospy import Time as ros_time
from datetime import datetime as dt


def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('output_path', default=False, type=str,
                        help='video file where kinect frames will be saved')
    parser.add_argument('annotation_file', metavar='text_file.txt', help='an annotation file')
    
    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    annotation_file = args.annotation_file
    output_path = args.output_path

    output_path = os.path.join(output_path, "results")

    topics = {"audio": "/asr_result",
              "dialog": "/dialog_response",
              "action": "/action_reco"}

    output_filename = {"audio": os.path.join(output_path, "asr_results.txt"),
                       "dialog": os.path.join(output_path, "dialog_results.txt"),
                       "action": os.path.join(output_path, "action_results.txt")}

    with open(annotation_file, "r") as anot_file:
        annotations = [line.strip('\n') for line in anot_file.readlines()]
    annotations = [line.split(" ") for line in annotations if line]
    start_times = [float(annotations[i][0]) for i in xrange(len(annotations))]
    end_times = [float(annotations[i][1]) for i in xrange(len(annotations))]
    # labels = [annotations[i][2] for i in xrange(len(annotations))]

    # Configure output_files
    if not os.path.isdir(output_path):
        os.mkdir(output_path)

    # Read bagfile
    print("Opening bagfile: " + bagfile)
    bag = rosbag.Bag(bagfile, 'r') # open bagfile
    info_dict = yaml.load(bag._get_yaml_info(), Loader=yaml.FullLoader)
    if 'topics' not in info_dict:
        print("No topics in '" + bagfile + "'. Check your rosbag.")
        sys.exit()
    else:
        topics_in_rosbag = [info_dict['topics'][i]['topic'] for i in xrange(len(info_dict['topics']))]
        for topic in topics.values():
            if topic not in topics_in_rosbag:
                print("No topic '" + topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
                print(topics_in_rosbag)
                del topics[topics.keys()[topics.values().index(topic)]]

    # Start Processing the bagfile
    start_timestamp = ros_time.from_sec(start_times[0]/1000000000)
    end_timestamp = ros_time.from_sec(end_times[-1]/1000000000)
    for modality in topics.keys():
        topic = topics[modality]
        print("Reading topic %s..." % topic)
        msg_gen = bag.read_messages(topics=topic)  # reset generator on each loop
        with open(output_filename[modality], "w") as out_fid:
            msg_counter = 0
            while True:
                try:  # get next frame
                    _, msg, t = msg_gen.next()
                except StopIteration:  # all frames have been catched
                    break
                if start_timestamp < t < end_timestamp:
                    msg_counter += 1
                    elapsed_time = (t - start_timestamp).to_sec()
                    out_fid.write("%s\t%s\n" % (dt.utcfromtimestamp(elapsed_time).strftime("%H:%M:%S.%f"), msg))
    print("\n")



if __name__ == '__main__':
    main(sys.argv)
