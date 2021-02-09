#!/usr/share/python3

# Imports

import os
import pickle as pkl
import numpy as np

import tools

# Functions

def process_poses(pose, feat_dim, \
        feat_dim_lim=75,
        feat_dim_tar=25,
        orig_idx=8,
        len_norm_idx=[12,9],
        cut_slice=slice(15)):
    """
    This function converts poses to an appropriate format.

    Inputs:
        pose: 1D numpy-array of integers, arranged as pairs or
            triplets of coordinates
        feat_dim: integer, number of dimensions per pose
    Outputs:
        joints: the final numpy-array of adjusted poses
    """

    # My guess is that feat_dim should always be equal
    # to len(pose). Also, I suspect that the only possible
    # values for feat_dim are 50 and 75.
    if (feat_dim < feat_dim_lim):
        dim = 2
    else:
        dim = 3
    joints_raw = np.reshape(pose, (dim, feat_dim_tar)) \
            .transpose()[cut_slice, :]

    # create a joints_raw-sized dummy array containing "origin" duplicates
    orig = np.matlib.repmat(joints_raw[orig_idx, :], \
            joints_raw.shape[0], 1)

    # calculate a length (L2 norm) between two reference joint points for normalization
    len_norm = np.linalg.norm( \
            joints_raw[len_norm_idx[0], :] \
            - joints_raw[len_norm_idx[1], :])

    # check if everything is clear and normalize the joints
    if (not np.isnan(sum(orig[0,:])) \
            and not np.isnan(len_norm) \
            and abs(len_norm) > 1e-5):
        
        # normalize and remove the origin joint
        joints_norm = (joints_raw - orig) / len_norm
        np.delete(joints_norm, orig_idx, 0)

        # all NaN entries are cast to zero
        joints_raw[np.isnan(joints_raw)] = 0
        
        # now we just flatten, note that this is row-major by default
        joints = joints_raw.flatten()
        
    else:
        print("CAUTION (@process_poses): some check failed, returning zeroed poses.")
        joints = np.zeros(1, dim*feat_dim_tar)

    return joints



def extract_poses(clip, params, flip_str='_flipped'):
    """
    Extracts poses from a rosbag clip and its flipped variant.
    """

    # Read from file
    body_points = tools.import_data(clip.rosbag)
    feat_dim = body_points.shape[1]
    filepath = clip.rosbag

    # Prepare for the flipped version
    file_dir, file_full = os.path.split(filepath)
    file_name, file_ext = os.path.splitext(file_full)
    points_flip_name = os.path.join(file_dir, \
            file_name+flip_str+file_ext)

    # Read from flipped file
    body_points_flip = tools.import_data(points_flip_name)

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


def extract_poses_wrapper(params, db_params):
    """
    This function basically wrapps the functionality
    of the extract_poses function, by applying
    it over all the clips described in the db_params.
    """
    
    # Parameter update
    params.features.frame_stride = \
            params.data_post_process.frame_stride
    
    clip_lens = []
    for c in range(len(db_params.clips)):
        print("Computing pose features for clip #{}..."
                .format(c))
        clip = db_params.clips(c)
        feats = extract_pose(clip, params.features)
        print("Number of pose frames is: {}"
                .format(len(feats[0])))
        clip_lens.append(len(feats[0]))
        
        # Instead of MatLab's parsave, use pickle serialization
        pkl.dump(np.array(feats), \
                os.paths.join(params.paths.features, "{}.pkl" \
				.format(clip.name)))

    print("Number of pose frames (min, max): ({}, {})"
            .format(min(clip_lens), max(clip_lens)))

# Driver code
