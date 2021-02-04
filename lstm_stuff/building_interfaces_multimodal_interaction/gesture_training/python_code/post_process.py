#!/usr/share/python3

# Imports

import os

import post_process_video

# Constants

OUTPUT_FNAME = 'extracted_frames'
ROSBAG_DESC_DIM = 3

# Classes

class Rosbag:
    """
    Basic encapsulation of the fields that comprise a "ROS bag"
    entity in the scope of this codebase.
    """

    def __init__(self, subject_name, rosfile, annot_file):
        self.subject_name = subject_name
        assert os.path.isfile(rosfile), "ROS file is missing {}".format(rosfile)
        assert os.path.isfile(annot_file), "Annotation file is missing {}".format(annot_file)
        self.rosfile = rosfile
        self.annot_file = annot_file

# Functions

def post_process(params):
    """
    This function manages the post_process_* function calls,
    iterating over a set of rosbags and generating outputs
    for each one.
    """
    
    # Loop through all the data in the input file
    roslist = []
    with open(params.dataset.files_list, 'r') as fin:

        # the expected format is 3 strings per line
        data_raw = [line.strip().split() for line in fin]
        for d in data_raw:
            if len(d) != ROSBAG_DESC_DIM:
                continue
            # append the new rosbag object to the list        
            roslist.append(Rosbag(*d))

    # Extract parameters necessary for post processing
    decim = params.data_post_process.decimation_factor
    crop_size = params.data_post_process.crop_size
    stride = params.data_post_process.frame_stride
    topic = params.data_post_process.topic

    # Set up output directory
    output_path = os.path.join(params.paths.features, OUTPUT_FNAME)
    if (not os.path.isdir(output_path)):
        os.mkdir(output_path)

    # Now loop over the files and execute the post-processing logic
    for r in roslist:
        post_process_video.post_process_video( \
                r.rosfile, r.annot_file, topic, output_path, \
                0, decim, stride, crop_size)
    
    print("Success, processed {} videos!".format(len(roslist)))
    

# Driver code
