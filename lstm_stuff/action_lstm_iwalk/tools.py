#!/usr/share/python3

# Imports

import numpy as np
import os

# Functions

def import_data(file_name, group_by='CG', dtype=np.float, delim=',', \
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

    GROUP_OPTS = ['CG', 'RG']

    # Check for file existence
    if (not os.path.isfile(file_name)):
        print("File {} not found, cannot import data!" \
                .format(file_name))
        raise IOError
    
    # Check for grouping validity:
    if (not group_by in GROUP_OPTS):
        print("Invalid group option: {}, available are: {}" \
                .format(group_by, str(GROUP_OPTS)))
        raise ValueError

    # Read stuff
    ret_data = np.genfromtxt(file_name, dtype=dtype, delimiter=delim, \
            missing_values=miss_vals, filling_values=fill_vals)
    
    if (group_by == GROUP_OPTS[1]):
        ret_data = ret_data.transpose()

    return ret_data


def conf_matrix(idx_true, idx_pred, ntypes):
    """
    Computes confusion matrix between idx_true (groundtruth), idx_pred (model output)
    and ntypes (total number of possible classes).
    """

    # Just a precaution to remove extraneous dimensions
    idx_true = idx_true.squeeze()
    idx_pred = idx_pred.squeeze()

    # Check the binary case (only two labels)
    if (ntypes == 2):
        idx = np.concatenate(idx_true, idx_pred)
        if (np.min(idx) >= -1 and np.max(idx) <= 1 and np.all(idx != 0)):
            idx_true += 2
            idx_pred += 2
            idx_true[idx_true == 3] = 2
            idx_pred[idx_pred == 3] = 2
        elif (np.min(idx) >= 0 and np.max(idx) <= 1):
            idx_true += 1
            idx_pred += 1

    # Actually compute the confusion matrix
    ret = np.zeros((ntypes, ntypes))
    for i in range(ntypes):
        vals = idx_pred[idx_true == i]
        for j in range(ntypes):
            ret[i, j] = np.sum(vals==j)
    
    print('Instance confusion:\n{}'.format(ret))
    # Normalize each entry by row sum and then return
    ret /= np.sum(ret, axis=1).reshape((-1, 1))
    return ret
