#!/usr/share/python3

# Imports

import numpy as np

import config_parser
import post_process
import config_ds_bm

# Constants

PARAM_SAVE_FMT = '{}_params.pkl'

# Functions

def run_online_exp(config_file):
    """
    Manager function for running a full experiment. Takes
    a YAML configuration file as input and executes all
    necessary steps to produce the output.
    """

    # Read the configuration file
    params = config_parser(config_file)
    pickle.dump(PARAM_SAVE_FMT.format(params.basename))

    if (params.state < 0.5):
        post_process(params)

    db_params = config_ds_bm(params.dataset)


# Driver code
