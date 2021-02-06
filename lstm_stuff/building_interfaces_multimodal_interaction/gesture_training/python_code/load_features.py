#!/usr/share/python3

# Imports

import os

# Functions

def load_features(clip, params):
    if (params.reuse.features \
            and os.isfile(os.path.join( \
            params.path.features, \
            "{}.mat".format(clip.name)))):
        try:
            return parload(os.path.join( \
                    params.paths.features, \
                    clip.name))
        except Exception:
            params.reuse.features = False
            return load_features(clip, params)
