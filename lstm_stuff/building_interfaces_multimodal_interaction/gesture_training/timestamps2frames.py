import sys
import cv2
import os
import code
import rosbag
from cv_bridge import CvBridge, CvBridgeError
import argparse
import re, csv
sys.settrace


def main(args):

    parser = argparse.ArgumentParser(description="Create Rest/NonRest annotations based on gestures' annotations.")
    parser.add_argument('bags_list_file', metavar='file.txt', help='file')
    parser.add_argument('--output_dir', '-o', default=False, type=str,
                        help='annotations output_dir dir')
    parser.add_argument('--stride', '-s', default=15, type=int,
                        help='rest/nonrest segment length')
    parser.add_argument('--limit', '-l', default=1000, type=int,
                        help='limit total number of segments per bagfile')
    topic = "/camera/rgb/image_color"

    # Parse arguments
    args = parser.parse_args()
    bags_list_file = args.bags_list_file
    output_dir = args.output_dir
    if not output_dir:
        (output_dir, _) = os.path.split(bags_list_file)
    elif not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    print "output dir: %s" % output_dir

    patients = []
    bagfiles = []
    annotation_files = []
    counter_patients = 0
    with open(bags_list_file) as bags_list:
        for line in bags_list:
            if line.startswith("#"):
                continue
            line = re.sub('[\r\n]', '', line)  # remove useless characters
            if (not line) or line.isspace():
                continue
            splitted_line = line.split(" ")
            #patient_num = int(re.findall('\d+', splitted_line[0])[0])
            patients.append(splitted_line[0])
            bagfiles.append(splitted_line[1])
            annotation_files.append(splitted_line[2])
            counter_patients += 1
    #print patients, bagfiles, annotation_files


    #code.interact(local=locals())
    for b in xrange(len(bagfiles)):
        print("Creating GAD annotations for bagfile %s" % bagfiles[b])
        (bag_dirName, bag_fileName) = os.path.split(bagfiles[b])
        (bag_fileBaseName, _)=os.path.splitext(bag_fileName)
        output_annotations_file = os.path.join(output_dir, bag_fileBaseName + '.srt')
        if os.path.isfile(output_annotations_file):
            continue

        bag = rosbag.Bag(bagfiles[b], 'r') # open bagfile
        timestamps = [msg[1].header.stamp.to_sec()*1000 for msg in bag.read_messages(topics = topic)]
        bag.close()

        with open(annotation_files[b], 'r') as f:
            annotations = [line.strip('\n') for line in f.readlines()]
            annotations = [line.split(" ") for line in annotations if line]
            start_times = [float(annotations[i][0]) for i in xrange(len(annotations))]
            end_times = [float(annotations[i][1]) for i in xrange(len(annotations))]
            labels = [annotations[i][2] for i in xrange(len(annotations))]

            start_frames = [min(enumerate(timestamps), key=lambda x: abs(x[1]-start_times[i_clip]))[0] for i_clip in xrange(len(annotations))]
            end_frames = [min(enumerate(timestamps), key=lambda x: abs(x[1]-end_times[i_clip]))[0] for i_clip in xrange(len(annotations))]
            num_frames = len(timestamps)



            with open(output_annotations_file, 'w') as out:
                for i in xrange(len(start_frames)):
                    out.write("%s %s %s\n" %(start_frames[i], end_frames[i], labels[i]))




if __name__ == '__main__':
    main(sys.argv)


