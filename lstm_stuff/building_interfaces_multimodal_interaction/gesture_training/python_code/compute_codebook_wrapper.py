#!/usr/share/python3

# Imports

import os

import numpy as np

# Functions

def random_sample(params, clips, data_usage, seed=None):
    """
    Draws a random sample of clips, based on the various input
    arguments.
    """

    max_len = 5000

    # Set up the seed
    if (seed):
        np.random.seed(seed)
    else:
        np.random.seed(0)

    # Set up the descriptor struct
    desc = params.features.descriptors
    features_all = munch.Munch;
    for d in desc:
        features_all[d] = [-1, -1]

    # Loop over clips
    num_clips = 0
    total_clips = len(clips)
    while (features_all[desc[0]] < data_usage \
            and num_clips < total_clips):

        # Print iteration info
        display = 'Randomly sampling features. Current number: {}. Target: {}. Number of clips: {}' \
                .format(features_all[desc[0]], data_usage, num_clips)
        msg_size = len(display)
        print(display)

        # Get a random clip
        random_clip = asdf # TODO what is this
        # TODO where does this come from
        feats = load_features(clips[random_clip[0]], params)
        if len(feats.info) > max_len:

            






def compute_codebook_wrapper(params, clips):
    """
    Computes a codebook of?
    """

    # Get feature descriptors
    d = params.features.descriptors
    d_codebook = [False] * len(d)

    # Check for codebook reusing
    if (params.reuse.codebooks):
        for i in range(len(d)):
            # TODO this is recovering a .mat file, change?
            if (os.isfile(os.path.join( \
                    params.paths.training, \
                    "codebook_{}.mat".format(d[i])))):
                d_codebook[i] = True
        if (all(d_codebook)):
            return  # in case of reusing AND all accounted for

    # Random sampling of clips
    features_all = np.random.choice( \
            params, \
            clips, \
            params.encoding.data_usage, \
            params.global_seed)

