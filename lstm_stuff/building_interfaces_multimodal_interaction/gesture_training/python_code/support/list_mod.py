#!/usr/bin/python3

# Imports

import os
import argparse

# Functions

def path_update(old_path, frag_len, new_base):
    """
    Updates an old path to contain a new base directory,
    maintaining some of the lower hierarchy structure
    of the original.
    """
    clean_old = os.path.normpath(old_path)
    clean_base = os.path.normpath(new_base)

    old_frags = [frag for frag in clean_old.split(os.sep) \
            if len(frag)>0]
    assert frag_len < len(old_frags), \
            'Too many path fragments to retain'

    return os.path.join( \
            clean_base, os.sep.join(old_frags[-frag_len:]))


def rebase_paths(data, idxs, frag_len, new_bases, uidx):
    """
    Wrapper function, rebasing multiple paths existing
    in the input data according to the specifications.
    """

    # Stay sane
    assert len(idxs) == len(new_bases), \
            'Input data dimension mismatch'
    
    # Loop over all data
    new_data = []
    for d in data:
        base = 0
        new_data.append([])

        # Loop over the entries in each line
        for i, elem in enumerate(d):
            if i in idxs:   # if in the target indices, update
                new_data[-1].append( \
                        path_update(elem, frag_len, new_bases[base]))
                base += 1
            else:   # otherwise pass through
                new_data[-1].append(elem)
    
    # unique-ify if necessary
    if uidx is not None:
        so_far = dict()
        for n, elem in enumerate(new_data):
            if elem[uidx] in so_far.keys():
                so_far[elem[uidx]] += 1
            else:
                so_far[elem[uidx]] = 0
            
            new_data[n][uidx] += '_'+str(so_far[elem[uidx]])

    subj = {elem[0 if uidx is None else uidx] for elem in new_data}
    print("Subjects encountered:")
    print(sorted(list(subj)))

    return new_data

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

def print_to_file(data, file_out, delim):
    """
    Print data to a file
    """
    if (not delim):
        delim = ' '
    with open(file_out, 'w') as fout:
        # [print(d) for d in data]
        [fout.write(delim.join(d)+'\n') for d in data]

# Driver code

def main(args):

    # Read arguments
    file_in = args.file_in
    file_out = args.file_out
    delim = args.delim
    idxs = args.idxs
    frag_len = args.frag_len
    new_bases = args.new_bases
    uidx = args.uid_field

    # Just in case everything is actually in the same directory
    if (len(new_bases) == 1 and len(idxs) > 1):
        new_bases = new_bases*len(idxs)

    # Core operations
    data_raw = parse_file(file_in, delim=delim)
    data_new = rebase_paths(data_raw, idxs, frag_len, new_bases, uidx)
    print_to_file(data_new, file_out, delim)


if __name__=='__main__':
    parser = argparse.ArgumentParser("""
        This script will convert a path list file to one
        consistent with your filesystem.
    """)
    parser.add_argument('file_in', help='input list file (text file)')
    parser.add_argument('file_out', help='output list file (text file)')
    parser.add_argument('--delim', '-d', help='delimiter expression (if a whitespace character leave empty)')
    parser.add_argument('--idxs', '-i', type=int, nargs='+', default=[1, 2], help='indices where the paths to change are (default: [1 2])')
    parser.add_argument('--frag_len', '-f', type=int, default=1, help='how many elements of the path should be preserved (default: 1, just the filename)')
    parser.add_argument('--uid_field', '-u', type=int, help='an index to unique-ify in case there are repetitions')
    parser.add_argument('new_bases', nargs='+', help='where the new base directories are going to be (if only one input is given here it will be broadcast to cover all target indices)')
    
    args = parser.parse_args()
    main(args)
