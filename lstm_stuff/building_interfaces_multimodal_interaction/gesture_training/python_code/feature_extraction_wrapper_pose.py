#!/usr/share/python3

# Imports

import os
import pickle as pkl
import numpy as np

from extract_features_pose import extract_features_pose

# Constants

# Functions

def feature_extraction_wrapper_pose(params, db_params):
    """
    This function basically wrapps the functionality
    of the extract_features_pose function, by applying
    it over all the clips described in the db_params.
    """
    
    # Housekeeping - TODO: does this alteration need to persist?
    params.features.frame_stride = params.data_post_process.frame_stride
    
    clip_lens = []
    for c in range(len(db_params.clips)):
        print("Computing pose features for clip #{}..."
                .format(c))
        clip = db_params.clips(c)
        feats = extract_features_pose(clip, params.features)
        print("Number of pose frames is: {}"
                .format(len(feats[0])))
        clip_lens.append(len(feats[0]))
        
        # Instead of MatLab's parsave, use pickle serialization
        pkl.dump(feats, os.paths.join(params.paths.features, clip.name))

    print("Number of pose frames (min, max): ({}, {})"
            .format(min(clip_lens), max(clip_lens)))

# Driver code
