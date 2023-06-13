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
    parser.add_argument('--output', '-o', default=False, type=str,
                        help='video file where frames will be saved')
    parser.add_argument('--topic', '-t', default="/camera/rgb/image_color",
                            help='the ROS topic to read from')
    parser.add_argument('--visualize', '-v', default=0, type=int, choices=[0,1],
                        help='show video')
    parser.add_argument('--custom_fps', '-fps', default='0', type=str, help='fps')
    
    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    topic = args.topic
    output = args.output
    visualize = args.visualize
    custom_fps = int(args.custom_fps)
    print bagfile, topic, output, visualize

    # Configure output video and annotation file (if applies)
    if output:
        (dirName, fileName) = os.path.split(output)
        (fileBaseName, fileExtension) = os.path.splitext(fileName)
        if not fileName:
            print("You did not specify output filename. Using the bagfile's base name.")
            (_, fileName) = os.path.split(bagfile)
            (fileBaseName, _) = os.path.splitext(fileName)
        output_video = os.path.join(dirName, fileBaseName + '.mp4')
        output_video_tmp = os.path.join(dirName, fileBaseName + '.avi')
        print(output_video)
    elif not visualize:
        print("You said that you do not want to visualize frames or save any video. I have no job...")
        sys.exit()

    # Make sure that the topic exists
    print("Opening bagfile: " + bagfile)
    bag = rosbag.Bag(bagfile, 'r')  # open bagfile
    info_dict = yaml.load(bag._get_yaml_info())
    if 'topics' not in info_dict:
        print("No topics in '" + bagfile + "'. Check your rosbag.")
        sys.exit()
    else:
        topics = [info_dict['topics'][i]['topic'] for i in xrange(len(info_dict['topics']))]
        if not topic in topics:
            print("No topic '" + topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
            print(topics)
            sys.exit()

    # Find video resolution and FPS
    msg_gen = bag.read_messages(topics=topic)  # reset generator on each loop
    bridge = CvBridge()
    try:  # get the first frame
        topic, msg, t = msg_gen.next()
        cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w, _ = cv_image.shape
    except StopIteration:  # all frames have been catched
        print("Error capturing the first frame!")
        sys.exit()
    if not custom_fps:
        timestamps = [msg[1].header.stamp.to_sec() for msg in bag.read_messages(topics=topic)]
        fps = len(timestamps) / (timestamps[-1] - timestamps[0])
    else:
        fps = custom_fps

    # Open output video and write annotations (if applies)
    if output:
        video_writer = cv2.VideoWriter()
        retval = video_writer.open(output_video_tmp, cv2.cv.CV_FOURCC('M', 'P', '4', 'V'), fps, (w,h))
    if visualize:
        cv2.namedWindow("Kinect - RGB", 1)

    # Start Processing the rosbag
    msg_gen = bag.read_messages(topics=topic)  # Reset generator on each loop
    bridge = CvBridge()
    # Read the rosbag until start frame
    while True:
        try:  # get next frame
            topic, msg, t = msg_gen.next()
        except StopIteration:  # all frames have been catched
            break
        cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if output:
            video_writer.write(cv_image)
        if visualize:
            cv2.imshow("Kinect - RGB", cv_image)
            key = cv2.waitKey(1)
    if visualize:
        cv2.destroyAllWindows()
    if output:
        video_writer.release()
        os.system('ffmpeg -i %s -c copy %s </dev/null' % (output_video_tmp, output_video))


if __name__ == '__main__':
    main(sys.argv)
