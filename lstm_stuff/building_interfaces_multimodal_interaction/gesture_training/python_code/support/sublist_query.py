#!/usr/bin/python3

# Imports

import os
import argparse

import scipy.io
import pickle as pkl
import numpy as np

# Functions

def load_files(matfile, pklfile):
    """
    Function that loads two files, one .mat
    and one .pkl
    """
    retmat = scipy.io.loadmat(matfile)
    with open(pklfile, 'rb') as fload:
        return retmat, pkl.load(fload)

"""
The following two functions come from here:
    https://www.reddit.com/r/learnpython/comments/2xqlwj/using_npwhere_to_find_subarrays/
"""

def rolling_window(a, window):
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

def findFirst_numpy(a, b):
    temp = rolling_window(a, b.shape[-1]).squeeze()
    print(temp.shape)
    result = np.where(np.all(temp == b, axis=1))
    print(result)
    #return result[0][0] if result else None
    return result[0] if result else None


def checks(obj_mat, obj_pkl, keys_mat, idxs_pkl):
    """
    Checks the respective elements for compatibility
    """
    ret = []
    for cnt, (k, i) in enumerate(zip(keys_mat, idxs_pkl)):
        elem1 = obj_mat[k].squeeze().reshape((1, obj_mat[k].shape[0]))
        elem2 = obj_pkl[i].squeeze().reshape((1, obj_pkl[i].shape[0]))

        print(elem1.shape)
        print(elem2.shape)

        if elem1 == elem2:
            ret.append('match')
        elif elem1.shape > elem2.shape:
            f12 = findFirst_numpy(elem1, elem2)
            if (f12 and len(f12) > 0):
                ret.append('sub[1->2]@{}'.format(f12))
            else:
                ret.append('failed')
        else:
            f21 = findFirst_numpy(elem2, elem1)
            if (f21 and len(f21) > 0):
                ret.append('sub[2->1]@{}'.format(f21))
            else:
                ret.append('failed')

    print(ret)
    return ret
            

def pretty_print(rets, matkeys, pklidxs):
    """
    Print a readable summary
    """
    print_string = ''
    for x,y,z in zip(rets, matkeys, pklidxs):
        print_string += x + ' @{ mat[' + \
                str(y) + '] & pkl[' + \
                str(z) + '] }\n'

    print("Comparison results are as follows:\n\n{}" \
            .format(print_string))



# Driver code

def main(args):
    matpath = args.matpath
    pklpath = args.pklpath
    matkeys = args.matkeys
    pklidxs = args.pklidxs

    objmat, objpkl = load_files(matpath, pklpath)

    rets = checks(objmat, objpkl, matkeys, pklidxs)
    pretty_print(rets, matkeys, pklidxs)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='''
        This script compares two different dump files.
    ''')
    
    parser.add_argument('matpath', help='path to .mat file')
    parser.add_argument('pklpath', help='path to .pkl file')
    parser.add_argument('keys', nargs='+', help='.mat keys to compare and then .pkl idxs')
    
    args = parser.parse_args()
    args.matkeys = args.keys[:len(args.keys)//2]
    args.pklidxs = [int(x) for x in args.keys[len(args.keys)//2:]]
    assert len(args.matkeys) == len(args.pklidxs), \
            'Expected equal numbers of comparison elements, got: \n{}\n{}' \
            .format(args.matkeys, args.pklidxs)

    main(args)






















