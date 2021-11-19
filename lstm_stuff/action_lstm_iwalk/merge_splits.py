#!/usr/bin/python3

# Imports

import pickle
import argparse
import copy


# Functions

def merge_splits(split_list):
    train_clips = set()
    test_clips = set()
    names = []
    
    for split in split_list:
        train_clips.update(split['training'])
        test_clips.update(split['testing'])
        names.append(split['name'])

    for t in test_clips:
        if t in train_clips:
            train_clips.remove(t)

    print("Training:\n{}\nTesting:\n{}" \
            .format(train_clips, test_clips))

    return { \
            'training': sorted(list(train_clips)), \
            'testing': sorted(list(test_clips)), \
            'name': '+'.join(names), \
            'msg': 'Multi-subject testing',\
            'test_subject': -1, \
            }


# Driver code

def main(args):
    fpath_in = args.file_in
    fpath_out = args.file_out

    data = None
    with open(fpath_in, 'rb') as fin:
        data = pickle.load(fin)

    data['splits'] = [merge_splits(data['splits'])]
    
    with open(fpath_out, 'wb') as fout:
        pickle.dump(data, fout)
        

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='''
    This script merges multiple testing splits into one common split.
    ''')

    parser.add_argument('file_in', help='.pkl db_params file')
    parser.add_argument('file_out', help='.pkl output file')

    args = parser.parse_args()

    main(args)
