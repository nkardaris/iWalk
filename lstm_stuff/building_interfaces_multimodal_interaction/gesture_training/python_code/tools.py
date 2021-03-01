#!/usr/share/python3

# Imports

import os
import numpy as np
import pickle as pkl

# Functions

def load_features(clip, params):
    """
    Load a pickle-serialized feature set.
    Note the file assumption - not .mat, .pkl.
    """
    with open(os.path.join(params.paths.features, \
            "{}.pkl".format(clip.name)), 'rb') as fload:
        return pkl.load(fload)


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


def check_paths(path, mode, mute=True):
    """
    This function checks for the FS availability of paths
    stored in a dictionary.

    Inputs:
        path: a dictionary (or Munch) containing either paths or
            other dictionaries. Paths must exist in leaves of the
            implicit tree structure, so that this function can
            be called recursively. All paths are assumed to be
            directory paths, NOT file paths.
        mode: can be one of "check" or "create". If the directory
            exists, both do nothing. If it doesn't, check raises
            an exception, while create attempts to create the
            directory.

    Outputs:
        None, only side-effects.
    """

    # if the input is a path, recur
    if isinstance(path, dict):
        for v in path.values():
            check_paths(v, mode, mute=mute)

    # otherwise actually check
    elif isinstance(path, str):
        if (not os.path.isdir(path)):
            if (mode == 'check'):
                print('Path does not exist: {}' \
                        .format(path))
            elif (mode == 'create'):
                try:
                    os.mkdir(path)
                    if not mute:
                        print("Created path: {}" \
                                .format(path))
                except Exception:
                    print("Cannot create path: {}" \
                            .format(path))
        elif (not mute):
            print('Path exists: {}' \
                    .format(path))
    else:
        print("Unknown mode {} given, expected one of: check, create." \
                .format(mode))
        raise ValueError

def compute_accuracy(preds, annots):
    """
    Compute accuracy score achieve by preds against annots.
    """
    
    preds = np.array(preds).squeeze().astype(np.int)
    annots = np.array(annots).squeeze().astype(np.int)

    assert preds.shape == annots.shape, \
            'Sizes of predictions ({}) and annotations ({}) should match.' \
            .format(preds.shape, annots.shape)

    return sum(preds == annots) / len(annots)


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
    
    # Normalize each entry by row sum and then return
    ret /= np.sum(ret, axis=1).reshape((-1, 1))
    return ret
    

def conf_mat_multi(classes, annots, num_classes):
    #print('WARN: not yet implemented')
    return np.eye(num_classes)





















