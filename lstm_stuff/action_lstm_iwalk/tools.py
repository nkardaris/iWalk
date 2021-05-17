#!/usr/share/python3

# Imports

import numpy as np

# Functions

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
