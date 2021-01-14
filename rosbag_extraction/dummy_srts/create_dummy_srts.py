import sys
import os
import code
import rosbag
import argparse
import yaml


def main(args):
    
    parser = argparse.ArgumentParser(description="Visualize kinect RGB frames existing in bagfiles and (optionaly) save them as videos.")
    parser.add_argument('rosbag_path', metavar='path', help='a ROS bagfile')
    parser.add_argument('--topic', '-t', default="/audiorecord",
                            help='the ROS topic to read from')
    # Parse arguments
    args = parser.parse_args()
    rosbag_path = args.rosbag_path
    topic = args.topic
    
    for bagfile in os.listdir(rosbag_path):
        if bagfile.endswith(".bag"):            
            # Read rosbag
            bag = rosbag.Bag(os.path.join(rosbag_path, bagfile), 'r') # open bagfile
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
            bag_ = bag.read_messages(topics=topic)
            timestamps = [msg.timestamp.to_sec() for msg in bag_]


            # Write srt
            #(dirName, fileName) = os.path.split(output)
            (fileBaseName, _)=os.path.splitext(bagfile)
            srt_filename = fileBaseName + '.srt'
            print srt_filename
            with open(srt_filename, "w") as srt_file:
                srt_file.write("%s %s %s" % ((timestamps[0] + 10) * 1000000000, (timestamps[-1] - 10) * 1000000000, "action"))

if __name__ == '__main__':
    main(sys.argv)
