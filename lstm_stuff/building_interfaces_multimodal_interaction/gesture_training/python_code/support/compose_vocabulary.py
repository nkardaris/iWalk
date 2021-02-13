#!/usr/bin/python3

# Imports

import os
import glob
import argparse

# Functions

def parse_file(file_name, delim=None):
    """
    Read a simple text file, with line data split using
    the delim string (usually a character, leaving
    the default value assumes whitespace).
    """
    ret = []
    with open(file_name, 'r') as fin:
        ret = [line.strip().split(delim) for line in fin]

    return ret

def parse_directories(paths, idx, delim=None, is_glob=False):
    """
    Parse multiple directories, scanning through all
    contained files.
    """
    voc = set()

    for d in paths:
        print('Processing files in {}'.format(d))
        if (not is_glob):
            flist = glob.glob(os.path.join(d, '*'))
        for f in flist:
            fdata = parse_file(f, delim=delim)
            for elem in fdata:
                voc.add(elem[idx])

    return voc

# Driver code

def main(args):
    paths = args.paths
    idx = args.idx
    delim = args.delim

    results = parse_directories(paths, idx, delim=delim)

    # Change this for different output functionality
    print('Done, final merged vocabulary is the following:')
    print(list(results))

if __name__ == '__main__':
    parser = argparse.ArgumentParser("""
        Simple utility to extract action vocabulary
        from multiple .srt annotation files.
    """)
    parser.add_argument('paths', nargs='+', help='input paths for files')
    parser.add_argument('--idx', '-x', type=int, default=2, help='column index where data is (default: 2)')
    parser.add_argument('--delim', '-d', help='delimiter expression (if a whitespace character leave empty)')

    args = parser.parse_args()
    main(args)
