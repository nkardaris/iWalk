#!/usr/share/python3

# Imports

import os
import numpy as np

# Constants
GROUP_OPTS = ['CG', 'RG']

# Functions

def import_data(file_name, group_by=GROUP_OPTS[0], dtype=np.float, delim=',', \
        miss_vals='', fill_vals=np.nan):
    """
    Generic file-reading utility function. Gets a comma-separated
    text file and reads the inputs into a list of
    lists and/or numpy-arrays, either in row or column
    groups.

    Inputs:
        file_name: a string, corresponding to the path
            to the input file
        group_by: one of two grouping options, for row- or
            column-based grouping of the inputs
        rest: matching arguments for numpy.genfromtxt()
    Outputs:
        A list of numpy-arrays in case the inputs are
        purely numeric, otherwise just a mixed list of
        lists of strings and/or numpy-arrays.
    """
    # Check for file existence
    if (not os.path.isfile(file_name)):
        print("File {} not found, cannot import data!".format(file_name))
        raise IOError
    
    # Check for grouping validity:
    if (not group_by in GROUP_OPTS):
        print("Invalid group option: {}, available are: {}" .format(group_by, str(GROUP_OPTS)))
        raise ValueError

    # Read stuff
    ret_data = np.genfromtxt(file_name, dtype=dtype, delimiter=delim, missing_values=miss_vals, filling_values=fill_vals)
    
    return ret_data

