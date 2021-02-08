#!/usr/share/python3

# Imports

import os
import pickle as pkl

# Functions

def load_features(clip, params):
    """
    Load a pickle-serialized feature set.
    Note the file assumption - not .mat, .pkl.
    """
    return pkl.load(os.path.join( \
            params.paths.features, \
            "{}.pkl".format(clip.name)))

