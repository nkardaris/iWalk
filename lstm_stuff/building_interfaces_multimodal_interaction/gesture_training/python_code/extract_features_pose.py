#!/usr/share/python3

# Imports

import os
import numpy as np

import process_pose    
#import import_data     # TODO: file format is unspecified

# TODO: need rosbag I/O & pose processing

# Constants
FLIP = '_flipped'

# Functions
def extractFeatures_pose(clip, params, varargin):
    """
    Wrapper function for extracting poses out of an
    appropriate rosbag clip.
    """
    return extractPose(clip, params)

def extractPose(clip, params):
    """
    Extract poses from a rosbag clip.
    """
    # Read from file
    body_points = importdata.importdata(clip.rosbag) # fix this
    feat_dim = body_points.shape[1]
    filepath = clip.rosbag

    # Prepare for the flipped version
    file_dir, file_full = os.path.split(filepath)
    file_name, file_ext = os.path.splitext(file_full)
    points_flip_name = os.path.join(file_dir, file_name+FLIP+file_ext)

    # Read from flipped file
    body_points_flip = importdata(points_flip_name)

    # Now process and store results in joints object
    joints = [] # a list of length 2, containing two 2D numpy arrays
    counter = 0

    # CAREFUL: loop boundaries are inclusive!
    for i in range(clip.startFrame, clip.endFrame+1):
        pose = body_points(max(i, 0), :)    # what is this indexing??
        joints[0][counter, :] = process_pose(pose, feat_dim)
        pose = body_points_flip(max(i, 0), :)
        joints[1][counter, :] = process_pose(pose, feat_dim)
        counter += 1

    # Return joints as the output
    return joints

# Driver code
# TODO: do we need driver code here? what goes in it?
