#!/usr/bin/python

# Imports

import os
import shutil
import argparse
import time

import multiprocessing as mp

# Functions

def parse_file(fname, idx=None, delim=None):
    data = []
    with open(fname, 'r') as fin:
        line_data = [line.strip().split(delim) for line in fin]
        if idx is None:
            data = line_data
        else:
            data = [ld[idx] for ld in line_data]

    return data


def copy_video_to_dir(src_path, dst_dir):
    fname = os.path.split(src_path)[-1]
    dst_path = os.path.join(dst_dir, fname) # keep same name
    shutil.copyfile(src_path, dst_path)


def copy_manager(flist, dst_dir):
    n_threads = min(mp.cpu_count()//2 + 2, len(flist))

    print('Parallel pool of {} workers starting...'.format(n_threads))
    
    pool = mp.Pool(n_threads)

    exec_args_list = []
    for f in flist:
        exec_args_list.append((f, dst_dir))
    
    pool.starmap(copy_video_to_dir, exec_args_list)

    pool.close()
    pool.join()


def execute(list_file, dst_dir, idx):
    print('Reading file list & extracting from {}'.format(idx))
    flist = parse_file(list_file, idx)
    print('Done, found {} files in total.'.format(len(flist)))

    print('Beginning copy operations to {}...'.format(dst_dir))
    start = time.time()
    copy_manager(flist, dst_dir)
    dt = time.time() - start
    print('Done, took {} secs'.format(dt))

# Driver code

def main(args):
    execute(args.list_file, args.dst_dir, args.idx)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="""
    Script to copy multiple files to a destination folder. File paths must be stored in a text file, one per line.
    """)

    parser.add_argument('list_file', help='the input text file')
    parser.add_argument('dst_dir', help='the destination directory')
    parser.add_argument('--idx', '-i', type=int, default=0, help='the index of the file where the data of interest is (starts at 0) [default: 0]')

    args = parser.parse_args()

    main(args)











