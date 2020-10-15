import sys
import cv2
import os
import code
#import rosbag
#from cv_bridge import CvBridge, CvBridgeError
import argparse
import yaml
import numpy as np
import re

def natural_key(string_):
    """See http://www.codinghorror.com/blog/archives/001018.html"""
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_)]

def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('bagfile', metavar='ros_bagfile.bag', help='a ROS bagfile')
    parser.add_argument('--output', '-o', default=False, type=str,
                        help='video file where kinect frames will be saved')    
    #parser.add_argument('--topic', '-t', default="/camera/rgb/image_color",
    #                        help='the ROS topic to read from')
    parser.add_argument('--visualize', '-v', default=0, type=int, choices=[0,1],
                        help='show video')
    parser.add_argument('--start', '-s', default=1, type=int, help='start frame')
    parser.add_argument('--end', '-e', default=2, type=int, help='end frame')
    parser.add_argument('--flip', '-f', default=0, type=int, choices=[0,1],
                        help='flip frames')
    parser.add_argument('--reverse', '-r', default=0, type=int, choices=[0,1],
                        help='reverse frames order')
    
    # Parse arguments
    args = parser.parse_args()
    bagfile = args.bagfile
    #topic = args.topic
    output = args.output
    visualize = args.visualize
    startFrame = args.start
    endFrame = args.end
    flip = args.flip
    reverse = args.reverse
    
    #print bagfile, annotation_file, topic, output, visualize
    #print bagfile
    #print output
    print startFrame, endFrame
    #print startFrame
    #print endFrame
    # find image size
    #input_file = os.path.join(bagfile, "image%06d.png" % 0)
    input_file = os.path.join(bagfile % 0)
    #print input_file
    cv_image = cv2.imread(input_file)
    height, width = cv_image.shape[:2]
    #print height, width
    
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
        output_video = os.path.join(dirName, fileBaseName + '.avi') 
        #print (dirName, fileName, fileBaseName, fileExtension)
        print(output_video)
    
   


    # Open output video and write annotations (if applies)
    if output:
        video_writer = cv2.VideoWriter()
        #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('P','I','M','1'), 30, (640,480))
        #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('M','P','4','V'), 30, (1920,1080))
        #retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('m','p','4','v'), 15, (width,height))
        retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('M','P','4','V'), 15, (width,height))
	#retval = video_writer.open(output_video, cv2.VideoWriter_fourcc('M','P','4','V'), 30, (1920,1080))
	#retval = video_writer.open(output_video, cv2.cv.CV_FOURCC('d','i','b',' '), 30, (1920,1024))

    if visualize:
        cv2.namedWindow("Kinect - RGB", 1)


    # Start Processing the bagfile
    #msg_gen= bag.read_messages(topics = topic) # reset generator on each loop
    #bridge = CvBridge()
    #frame_counter = 0
    #while (True):
    #for filename in sorted(os.listdir(bagfile),key=natural_key):
    for_list = range(startFrame,endFrame)
    if reverse:
        for_list = range(endFrame,startFrame,-1)
    for frame_counter in for_list:
        #try: # get next frame
            #topic, msg, t = msg_gen.next()
        #except StopIteration: # all frames have been catched
        #    break
        #cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        #cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        #print filename
        input_file = os.path.join(bagfile % frame_counter)
        #print input_file
        #cv_image = cv2.imread(bagfile + filename)
        cv_image = cv2.imread(input_file)
        if flip:
            cv_image = cv2.flip(cv_image,1)
        if output:
            video_writer.write(cv_image)
        #frame_counter += 1
        #print frame_counter
        #cv_image = np.array(cv_image, dtype=np.float32)
        #cv2.normalize(cv_image, cv_image, 0, 1, cv2.NORM_MINMAX)
	
	#crop_img = cv_image[1:1080, 600:1400]
        #cv_image = crop_img
        #crop_img = cv_image
	
	#cv2.imshow("Kinect - RGB", cv_image)
        #key = cv2.waitKey(25)
        #key = cv2.waitKey(1)
        #print key
        #if key==1048689 or key==1179729 or key==65617 or key==113:
        #    if output:
        #        print("You stopped the process before all frames have been read.\n The output video will be incomplete.")
        #    break
    
    if visualize:
        cv2.destroyAllWindows()
    if output:
        video_writer.release()

if __name__ == '__main__':
    main(sys.argv)

