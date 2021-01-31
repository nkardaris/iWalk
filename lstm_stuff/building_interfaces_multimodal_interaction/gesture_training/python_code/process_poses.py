#!/usr/share/python3

# Imports

import numpy as np
import numpy.matlib

# Constants
# WARNING: constants with ML as a comment came from MatLab by subtracting 1 due to the indexing offset.

ACC = 1e-5
FEAT_DIM_LIM = 75
FEAT_DIM_TAR = 25
ORIG_IDX = 8    # ML
LEN_NORM_IDX = [12, 9]  # ML
CUT_SLICE = slice(15)    # ML

# Functions

def process_poses(pose, feat_dim):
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
    if (feat_dim < FEAT_DIM_LIM):
        dim = 2
    else:
        dim = 3
    joints_raw = np.reshape(pose, (dim, FEAT_DIM_TAR)).transpose()[CUT_SLICE, :]

    # create a joints_raw-sized dummy array containing "origin" duplicates
    orig = np.matlib.repmat(joints_raw[ORIG_IDX, :], joints_raw.shape[0], 1)

    # calculate a length (L2 norm) between two reference joint points for normalization
    len_norm = np.linalg.norm(joints_raw[LEN_NORM_IDX[0], :] - joints_raw[LEN_NORM_IDX[1], :])

    # check if everything is clear and normalize the joints
    if (not np.isnan(sum(orig[0,:])) \
            and not np.isnan(len_norm) \
            and abs(len_norm) > ACC):
        
        # normalize and remove the origin joint
        joints_norm = (joints_raw - orig) / len_norm
        np.delete(joints_norm, ORIG_IDX, 0)

        # all NaN entries are cast to zero
        joints_raw[np.isnan(joints_raw)] = 0
        
        # now we just flatten, note that this is row-major by default
        joints = joints_raw.flatten()
        
    else:
        print("CAUTION (@process_poses): some check failed, returning zeroed poses.")
        joints = np.zeros(1, dim*FEAT_DIM_TAR)

    return joints





