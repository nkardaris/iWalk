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


def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('annotation_file', metavar='text_file.txt', help='an annotation file')
    parser.add_argument('--output', '-o', default=False, type=str,
                        help='txt file where kinect frames will be saved')
    parser.add_argument('--topic', '-t', default="/camera/rgb/image_color",
                            help='the ROS topic to read from')
    parser.add_argument('--laser_fps', '-fps', default='30', type=str, help='video height')
    
    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    annotation_file = args.annotation_file
    topic = args.topic
    output = args.output
    v_fps = int(args.laser_fps)

    print bagfile, annotation_file, topic, output
    v_per = 1/float(v_fps)*1000
    print "laser", v_fps, v_per
    
    if (not output):
        print("You said that you do not want to save any data. I have no job...")
        sys.exit()

    # Configure output video and annotation file (if applies)
    if output:
        (dirName, fileName) = os.path.split(output)
        (fileBaseName, fileExtension)=os.path.splitext(fileName)
        if not fileName:
            print("You did not specify output filename. Using the bagfile's base name.")
            (_, fileName) = os.path.split(bagfile)
            (fileBaseName, _)=os.path.splitext(fileName)
        output_file = os.path.join(dirName, fileBaseName + '_ranges.csv')
        output_file1 = os.path.join(dirName, fileBaseName + '_intensities.csv')
        #print (dirName, fileName, fileBaseName, fileExtension)
        print(output_file)
    
       
    # read bagfile
    image_list = [] # frame buffer
    print("Opening bagfile: " + bagfile)
    bag = rosbag.Bag(bagfile, 'r') # open bagfile
    info_dict = yaml.load(bag._get_yaml_info())
    if ('topics' not in info_dict):
        print("No topics in '" + bagfile + "'. Check your rosbag.")
        sys.exit()
    else:
        topics = [info_dict['topics'][i]['topic'] for i in xrange(len(info_dict['topics']))]
        if not topic in topics:
            print("No topic '" + topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
            print(topics)
            sys.exit()
    timestamps = [msg[1].header.stamp.to_sec() * 1000 for msg in bag.read_messages(topics=topic)]
    #code.interact(local=locals())
    print("Read Bagfile: DONE")

    # Read synced timestamps
    
    with open(annotation_file, "r") as anot_file:
        annotations = [line.strip('\n') for line in open(annotation_file, "r").readlines()]
        annotations = [line.split(" ") for line in annotations if line]
        start_times = [float(annotations[i][0]) for i in xrange(len(annotations))]
        end_times = [float(annotations[i][1]) for i in xrange(len(annotations))]
        #start_times[0]=max(start_times[0],win_timestamps[0])
        #end_times[0]=min(end_times[0],win_timestamps[-1])
        start_frames = [min(enumerate(timestamps), key=lambda x: abs(x[1] - t))[0] for t in start_times]
        end_frames = [min(enumerate(timestamps), key=lambda x: abs(x[1] - t))[0] for t in end_times] 
    print start_times[0],end_times[-1]
    print start_frames[0],end_frames[-1]

    with open('frames.txt', "w") as frame_file:
        print end_times[-1]-start_times[0]
        #frames = [min(enumerate(timestamps), key=lambda x: abs(x[1] - t))[0] for t in np.arange(start_times[0],end_times[0],v_per).tolist()]
        begin_frame = 0
        frames = []
        for t in np.arange(start_times[0],end_times[-1],v_per).tolist():
            min_tmp = float('Inf')
            for x in range(begin_frame,len(timestamps)):
                dist_tmp = abs(timestamps[x] - t)
                if (dist_tmp<min_tmp):
                    min_tmp = dist_tmp
                    begin_frame = x
                if (dist_tmp>min_tmp) and (min_tmp<float('Inf')):
                    frames.append(begin_frame)
                    break
        print len(frames)
        fps_real = len(frames)/((end_times[-1]-start_times[0])/1000.0)
        print fps_real
        frames_diff = np.diff(frames)
        frames_diff = np.insert(frames_diff,0,1)
        for fi in frames_diff:
            frame_file.write("%d\n" % fi)

    if output:
        f1 = open(output_file, 'w')
        f2 = open(output_file1, 'w')
    # Start Processing the bagfile
    msg_gen= bag.read_messages(topics = topic) # reset generator on each loop
    frame_counter = 0
    # Read bagfile until start frame
    while (frame_counter < start_frames[0]):
        try: # get next frame
            topic, msg, t = msg_gen.next()
        except StopIteration: # all frames have been catched
            break
        frame_counter += 1
    print frame_counter
    for i in xrange(len(frames_diff)):
        #print frames_diff[i]
        for j in range(frames_diff[i]):
            try: # get next frame
                topic, msg, t = msg_gen.next()
            except StopIteration: # all frames have been catched
                break
            frame_counter += 1
        ranges = ",".join([str(x) for x in list(msg.ranges)])
        intensities = ",".join([str(x) for x in list(msg.intensities)])
        #print len(msg.ranges)
        if output:
            f1.write("%s\n" % ranges)
            f2.write("%s\n" % intensities)

    if output:
        f1.close()
        f2.close()

if __name__ == '__main__':
    main(sys.argv)
