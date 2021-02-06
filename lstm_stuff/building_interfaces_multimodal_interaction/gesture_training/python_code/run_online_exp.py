#!/usr/share/python3

# Imports

import os

import pickle as pkl
import numpy as np

import config_parser as cp
import post_process as pp
import config_dataset_bm as cdb
import feature_extraction_wrapper_pose as fewp
import compute_codebook_wrapper as ccw
from tools import check_paths

# Functions

def run_online_exp(config_file):
    """
    Manager function for running a full experiment. Takes
    a YAML configuration file as input and executes all
    necessary steps to produce the output.
    """

    # Read the configuration file and start processing the data
    params = cp.config_parser(config_file)
    pkl.dump(params, '{}_params.pkl'.format(params.basename))

    if (params.state < 0.5):
        pp.post_process(params)

    # Set up the dataset
    db_params = cdb.config_dataset_bm(params.dataset)
    pkl.dump(db_params, '{}_db_params.pkl'.format(params.basename))
    
    if (params.state < 1):
        # TODO this assumes pose is required
        fewp.feature_extraction_wrapper_pose(params, db_params)
    
    # Set up paths and splits
    params.paths.training_root = params.paths.training
    params.paths.testing_root = params.paths.testing
    params.paths.encodings_root = params.paths.encodings
    splits = db_params.splits
    params.reuse.features = True

    for i, s in enumerate(splits):
        print("\nAt split #{}: {}" \
                .format(i, s.msg))
        tri = s.training
        tr_clips = db_params.clips(tri)
        params.paths.training = os.path.join( \
                params.paths.training_root, \
                s.name)
        params.paths.testing = os.path.join( \
                params.paths.testing_root, \
                s.name)
        check_paths(params.paths.training, 'create')
        check_paths(params.paths.testing, 'create')
        check_paths(params.paths.encodings, 'create')

        # Codebook management
        if params.state < 2:
            ccw.compute_codebook_wrapper(params, tr_clips, \
                    params.global_seed)

        # Feature retrieval
        if params.state < 3:
            pass
        #TODO This contains parallelization!
        # -> what python library should we use?

# Driver code




















