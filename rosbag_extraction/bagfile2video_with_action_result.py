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
from datetime import datetime as dt
from scipy import ndimage


def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('annotation_file', metavar='text_file.txt', help='an annotation file')
    parser.add_argument('--output', '-o', default=False, type=str,
                        help='video file where kinect frames will be saved')    
    parser.add_argument('--topic', '-t', default="/camera/rgb/image_color",
                            help='the ROS topic to read from')
    parser.add_argument('--action_topic', '-at', default="/action_reco",
                            help='the ROS topic with the action recognition results')
    parser.add_argument('--visualize', '-v', default=0, type=int, choices=[0,1],
                        help='show video')
    parser.add_argument('--video_height', '-v_h', default='1080', type=str, help='video height')
    parser.add_argument('--video_width', '-v_w', default='1920', type=str, help='video width')
    parser.add_argument('--video_fps', '-fps', default='30', type=str, help='video height')
    
    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    annotation_file = args.annotation_file
    topic = args.topic
    output = args.output
    visualize = args.visualize
    action_topic = args.action_topic
    v_h = int(args.video_height)
    v_w = int(args.video_width)
    v_fps = int(args.video_fps)

    print bagfile, annotation_file, topic, output, visualize
    v_per = 1/float(v_fps)*1000
    print "video", v_h, v_w, v_fps, v_per
    
    if (not output) and (not visualize):
        print("You said that you do not want to visualize frames or save any video. I have no job...")
        sys.exit()

    # Configure output video and annotation file (if applies)
    if output:
        (dirName, fileName) = os.path.split(output)
        (fileBaseName, fileExtension)=os.path.splitext(fileName)
        if not fileName:
            print("You did not specify output filename. Using the bagfile's base name.")
            (_, fileName) = os.path.split(bagfile)
            (fileBaseName, _)=os.path.splitext(fileName)
        output_video = os.path.join(dirName, fileBaseName + '_with_action.mp4')
        output_video_tmp = os.path.join(dirName, fileBaseName + '_with_action.avi')
        output_annotations = os.path.join(dirName, fileBaseName + '.txt')
        #print (dirName, fileName, fileBaseName, fileExtension)
        print(output_video)
    
       
    # read bagfile
    image_list = [] # frame buffer
    print("Opening bagfile: " + bagfile)
    bag = rosbag.Bag(bagfile, 'r') # open bagfile
    info_dict = yaml.load(bag._get_yaml_info(), Loader=yaml.FullLoader)
    if ('topics' not in info_dict):
        print("No topics in '" + bagfile + "'. Check your rosbag.")
        sys.exit()
    else:
        topics = [info_dict['topics'][i]['topic'] for i in xrange(len(info_dict['topics']))]
        if not topic in topics:
            print("No topic '" + topic + "' in rosbag '" + bagfile + "'. Available topics in this file are:")
            print(topics)
            sys.exit()
    timestamps = [msg[1].header.stamp.to_nsec()/1000000 for msg in bag.read_messages(topics=topic)]
    #code.interact(local=locals())
    action_results = [msg.message.data for msg in bag.read_messages(topics=action_topic)]
    action_results_timestamps =[msg.timestamp for msg in bag.read_messages(topics=action_topic)]



    print("Read Bagfile: DONE")

    # Read synced timestamps
    
    with open(annotation_file, "r") as anot_file:
        annotations = [line.strip('\n') for line in open(annotation_file, "r").readlines()]
        annotations = [line.split(" ") for line in annotations if line]
        start_times = [float(annotations[i][0])/1000000 for i in xrange(len(annotations))]
        end_times = [float(annotations[i][1])/1000000 for i in xrange(len(annotations))]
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

    with open(annotation_file, "r") as anot_file:
        annotations = [line.strip('\n') for line in open(annotation_file, "r").readlines()]
        annotations = [line.split(" ") for line in annotations if line]
        start_times = [float(annotations[i][0]) for i in xrange(len(annotations))]
        end_times = [float(annotations[i][1]) for i in xrange(len(annotations))]
        labels = [annotations[i][2] for i in xrange(len(annotations))]
    start_times_new = [(st - start_times[0])/1000 for st in start_times]
    end_times_new = [(et - start_times[0])/1000 for et in end_times]
    # Write annotations
    with open(output_annotations, "w") as a:
        for l in xrange(len(labels)):
            a.write("action\t%s\t%s\t%s\n" % (labels[l], dt.utcfromtimestamp(start_times_new[l]).strftime("%H:%M:%S.%f"),
                                           dt.utcfromtimestamp(end_times_new[l]).strftime("%H:%M:%S.%f")))


    # Open output video and write annotations (if applies)
    if output:
        video_writer = cv2.VideoWriter()
        #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('P','I','M','1'), 30, (640,480))
        #HD
        retval = video_writer.open(output_video_tmp, cv2.cv.CV_FOURCC('M', 'P', '4', 'V'), fps_real, (v_w,v_h))
        #SD
        #retval = video_writer.open(output_video_tmp, cv2.cv.CV_FOURCC('M', 'P', '4', 'V'), fps_real, (512,424))
        #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('M','P','4','V'), 30, (512,424))
        #retval = video_writer.open(output_video_tmp, cv2.VideoWriter_fourcc('m','p','4','v'), fps_real, (1920,1080))
   	    #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('d','i','b',' '), 30, (1920,1024))
    if visualize:
        cv2.namedWindow("Kinect - RGB", 1)
        
    # Start Processing the bagfile
    msg_gen= bag.read_messages(topics = topic) # reset generator on each loop
    bridge = CvBridge()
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
        cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        # Find the closest action result
        closest_action_res_i = min(range(len(action_results_timestamps)), key=lambda i: abs(action_results_timestamps[i]-t))
        #print(abs(t.to_sec() - action_results_timestamps[closest_action_res_i].to_sec()))
        if abs(t.to_sec() - action_results_timestamps[closest_action_res_i].to_sec()) < 0.1:
            #print("OK")
            cv_image = ndimage.rotate(cv_image, -270)
            cv2.putText(cv_image, '%s' % action_results[closest_action_res_i], (30, 50), cv2.FONT_HERSHEY_DUPLEX,
                        1.5, (0, 0, 255), 2, cv2.CV_AA)
            cv_image = ndimage.rotate(cv_image, -90)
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
