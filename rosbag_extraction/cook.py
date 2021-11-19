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
from scipy import ndimage
from datetime import datetime as dt


def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('--results_file', '-r', default=None, metavar='file.txt', help='topic file')
    parser.add_argument('--image_topic', '-it', default="/camera/rgb/image_color",
                            help='the ROS topic to read from')
    parser.add_argument('--results_topic', '-rt', default="/camera/rgb/image_color",
                            help='the ROS topic to read from')
    parser.add_argument('--visualize', '-v', default=0, type=int, choices=[0, 1],
                        help='show video')
    parser.add_argument('--video_output', '-o', default=None, help='''extract video with augmented results' timestamps''')

    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    results_file = args.results_file
    image_topic = args.image_topic
    results_topic = args.results_topic
    results_file = args.results_file
    visualize = args.visualize
    video_output = args.video_output
    if video_output:
        (dirName, fileName) = os.path.split(video_output)
        (fileBaseName, fileExtension)=os.path.splitext(fileName)
        if not fileName:
            print("You did not specify output filename. Using the bagfile's base name.")
            (_, fileName) = os.path.split(bagfile)
            (fileBaseName, _)=os.path.splitext(fileName)
        output_video = os.path.join(dirName, fileBaseName + '.mp4')
        output_video_tmp = os.path.join(dirName, fileBaseName + '.avi')

    print bagfile, image_topic, results_topic, results_file, visualize

    try: ## Load data
        with open('temp.pickle', 'rb') as PickleFile:
            (img_timestamps, res_timestamps, results, results_augmented) = pickle.load(PickleFile)
        bag = rosbag.Bag(bagfile, 'r')  # open bagfile
    except:
        # Read bagfile
        print("Opening bagfile: " + bagfile)
        bag = rosbag.Bag(bagfile, 'r') # open bagfile
        info_dict = yaml.load(bag._get_yaml_info())
        if 'topics' not in info_dict:
            print("No topics in '" + bagfile + "'. Check your rosbag.")
            sys.exit()
        else:
            topics = [info_dict['topics'][i]['topic'] for i in xrange(len(info_dict['topics']))]
            if not image_topic in topics:
                print("No topic '" + image_topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
                print(topics)
                sys.exit()
            if not results_topic in topics:
                print("No topic '" + results_topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
                print(topics)
                sys.exit()
        img_timestamps = [float(msg[2].to_nsec()) for msg in bag.read_messages(topics=image_topic)]
        res_timestamps = [float(msg[2].to_nsec()) for msg in bag.read_messages(topics=results_topic)]
        results = [str(msg[1]).split(' ', 1)[1] for msg in bag.read_messages(topics=results_topic)]
        markers = [msg[1] for msg in bag.read_messages(topics='/person_pose/marker')]
        # for msg in bag.read_messages(topics=results_topic):
        #     pass
        print("Read Bagfile: DONE")

        # res_timestamps_augmented = [min(res_timestamps, key=lambda x:abs(x-t)) for t in img_timestamps]
        # results_augmented = [results[res_timestamps.index(t)] for t in res_timestamps_augmented]
        results_augmented = [results[res_timestamps.index(min(res_timestamps, key=lambda x:abs(x-t)))]
                             for t in img_timestamps]

        with open('temp.pickle', 'wb') as PickleFile:
            pickle.dump((img_timestamps, res_timestamps, results, results_augmented), PickleFile)

    if results_file:
        if not os.path.isfile(results_file):
            with open(results_file, 'w') as f:
                for res, t in zip(results_augmented, img_timestamps):
                    f.write("%d %s\n" % (t, res))
        else:
            res_timestamps_augmented_new = []
            results_augmented_new = []
            with open(results_file, 'r') as f:
                for line in f.readlines():
                    # print(line)
                    res_timestamps_augmented_new.append(line.split()[0])
                    results_augmented_new.append(line.rstrip('\n').split(' ', 1)[1])




    if video_output:
        bridge = CvBridge()
        msg_gen = bag.read_messages(topics=image_topic)
        _, msg, _ = msg_gen.next()
        cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        cv_image = cv2.transpose(cv_image)
        cv_image = cv2.flip(cv_image, 0)

        v_h, v_w, _ = cv_image.shape
        fps = len(img_timestamps) / ((img_timestamps[-1] - img_timestamps[0])/1000000000)
        video_writer = cv2.VideoWriter()
        retval = video_writer.open(output_video_tmp, cv2.cv.CV_FOURCC('M', 'P', '4', 'V'), fps, (v_w, v_h))

        msg_gen = bag.read_messages(topics=image_topic)
        frame_counter = 0
        while True:
            try:  # get next frame
                topic, msg, t = msg_gen.next()
                cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
                cv_image = cv2.transpose(cv_image)
                cv_image = cv2.flip(cv_image, 0)
                # cv2.putText(cv_image, '%d' % img_timestamps[frame_counter], (20, 20), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                #             (0, 0, 255), 1, cv2.CV_AA)
                # cv2.putText(cv_image, '%s' % results_augmented[frame_counter], (20, 60), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                #             (0, 0, 255), 1, cv2.CV_AA)
                # if 'results_augmented_new' in locals():
                #     cv2.putText(cv_image, '%s' % results_augmented_new[frame_counter], (20, 80), cv2.FONT_HERSHEY_DUPLEX,
                #                 0.7, (0, 255, 0), 1, cv2.CV_AA)

                if 'results_augmented_new' in locals():
                    cv2.putText(cv_image, '%s' % results_augmented_new[frame_counter], (30, 50), cv2.FONT_HERSHEY_DUPLEX,
                                1.5, (0, 0, 255), 2, cv2.CV_AA)
                video_writer.write(cv_image)
                frame_counter += 1
                # print(frame_counter)
            except StopIteration:  # all frames have been catched
                break
        video_writer.release()
        os.system('ffmpeg -i %s -c copy %s </dev/null' % (output_video_tmp, output_video))




if __name__ == '__main__':
    main(sys.argv)
