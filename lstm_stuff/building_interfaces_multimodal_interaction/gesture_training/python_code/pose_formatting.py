#!/usr/share/python3

# Imports

import os
import pickle as pkl
import multiprocessing as mp
import numpy as np
import numpy.matlib

import tools

# Functions

def process_poses(pose, feat_dim, \
        feat_dim_lim=75,
        feat_dim_tar=25,
        orig_idx=8,
        len_norm_idx=[12,9],
        slice_start=0, slice_end=15):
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
    cut_slice = slice(slice_start, slice_end)
    joints_raw = np.reshape(pose, (feat_dim_tar, dim))[cut_slice, :]

    # create a joints_raw-sized dummy array containing "origin" duplicates
    orig = np.matlib.repmat(joints_raw[orig_idx, :], \
            joints_raw.shape[0], 1)

    # calculate a length (L2 norm) between two reference joint points for normalization
    len_norm = np.linalg.norm( \
            joints_raw[len_norm_idx[0], :] \
            - joints_raw[len_norm_idx[1], :])

    # check if everything is clear and normalize the joints
    flag = 0
    if (not np.isnan(sum(orig[0,:])) \
            and not np.isnan(len_norm) \
            and abs(len_norm) > 1e-5):
        
        # normalize and remove the origin joint
        joints_norm = (joints_raw - orig) / len_norm
        joints_del = np.delete(joints_norm, orig_idx, 0)
        # all NaN entries are cast to zero
        joints_del[np.isnan(joints_del)] = 0
        
        # now we just flatten, note that this is row-major by default
        joints = joints_del.flatten()
        
    else:
        if np.isnan(sum(orig[0, :])):
            flag += 1
        if np.isnan(len_norm):
            flag += 10
        if abs(len_norm) <= 1e-5:
            flag += 100
        #print("CAUTION (@process_poses): check failed (code: {}), returning zeroed poses." \
        #        .format(flag))
        joints = np.zeros((1, dim*14))#(slice_end-slice_start-1)))   # -1 for the origin

    return (flag == 0), joints



def extract_poses(clip, params, flip_str='_flipped'):
    """
    Extracts poses from a rosbag clip and its flipped variant.
    """

    # Read from file
    print("File is: "+clip.rosbag)
    body_points = tools.import_data(clip.rosbag)
    feat_dim = body_points.shape[1]

    # Prepare for the flipped version
    filepath = clip.rosbag
    file_dir, file_full = os.path.split(filepath)
    file_name, file_ext = os.path.splitext(file_full)
    points_flip_name = os.path.join(file_dir, \
            file_name+flip_str+file_ext)

    # Read from flipped file
    body_points_flip = tools.import_data(points_flip_name)

    # Extended debugging only
    #with open("/home/iasmanis/Documents/{}.pkl".format(clip.name), 'wb') as fdump:
    #    pkl.dump([body_points, body_points_flip], fdump)
    #    raise ValueError

    # Get the clip frame boundaries
    csf = int(clip.startFrame)
    cef = int(clip.endFrame)
    
    # Now process and store results in joints object
    
    # joints is a length 2 list containing numpy arrays,
    # the first for regular and the second for flipped videos
    exp_feat_shape = (cef-csf+1, 14*3)    # WARNING - hardcoded, sorry
    joints = [np.zeros(exp_feat_shape), np.zeros(exp_feat_shape)]

    # CAREFUL: loop boundaries are inclusive!
    counter = 0
    zero_cnt = 0
    zero_flip_cnt = 0
    # TODO I changed the boundaries here, was getting out-of-bounds @ i==len(array)
    for i in range(csf-1, cef):
        pose = body_points[max(i, 0), :]    # what is this indexing??
        nzero, joints[0][counter, :] = process_poses(pose, feat_dim)
        if not nzero:
            zero_cnt += 1
        pose_flipped = body_points_flip[max(i, 0), :]
        nzero, joints[1][counter, :] = process_poses(pose_flipped, feat_dim)
        if not nzero:
            zero_flip_cnt += 1
        counter += 1

    print("Out of {} frames, {} normal and {} flipped had zero-poses ({:.3f}%)." \
            .format(counter, zero_cnt, zero_flip_cnt, \
            (zero_cnt+zero_flip_cnt)/counter/2*100))

    # Extended debugging only
    #with open("/home/iasmanis/Documents/joints_{}.pkl".format(clip.name), 'wb') as fdump:
    #    pkl.dump(joints, fdump)
    #    raise ValueError

    # Return joints as the output
    return joints


def extract_poses_wrapper(params, db_params, debug_start=None):
    """
    This function basically wrapps the functionality
    of the extract_poses function, by applying
    it over all the clips described in the db_params.
    """
    
    # Parameter update
    # TODO: this is completely missing, what value should it have?
    if (hasattr(params, 'data_post_process')):
        params.features.frame_stride = \
                params.data_post_process.frame_stride
    else:
        params.features.frame_stride = 1
    
    clip_lens = []

    # If we aren't debugging, multithread!
    if (not debug_start):
        
        n_threads = mp.cpu_count()//2 + 2

        print('Beginning parallel pool of order {} for feature extraction' \
                .format(n_threads))

        # setup parallel pool
        pool = mp.Pool(n_threads)

        # dispatch computations
        result_feats = pool.starmap(extract_poses, \
                [(clip, params.features) for clip in db_params.clips])

        # wrap up
        pool.close()
        pool.join()

        # post process results and save to disk
        for i, feats in enumerate(result_feats):
            print('Clip #{} has {} frames.' \
                    .format(i, len(feats[0])))
            clip_lens.append(len(feats[0]))
            # Instead of MatLab's parsave, use pickle serialization
            clip = db_params.clips[i]
            with open(os.path.join(params.paths.features, "{}.pkl" \
                    .format(clip.name)), 'wb') as fdump:
                pkl.dump(np.array(feats), fdump)
    else:
        # else debug the data serially
        for i, clip in enumerate(db_params.clips):

            # skip unnecessary
            if (i < debug_start):
                continue
            
            print("Computing pose features for clip #{}..."
                    .format(i))
            feats = extract_poses(clip, params.features)
            print("Number of pose frames is: {}"
                    .format(len(feats[0])))
            clip_lens.append(len(feats[0]))

            # Instead of MatLab's parsave, use pickle serialization
            with open(os.path.join(params.paths.features, "{}.pkl" \
                    .format(clip.name)), 'wb') as fdump:
                pkl.dump(np.array(feats), fdump)


        
    print("Number of pose frames (min, max): ({}, {})"
            .format(min(clip_lens), max(clip_lens)))

# Driver code
