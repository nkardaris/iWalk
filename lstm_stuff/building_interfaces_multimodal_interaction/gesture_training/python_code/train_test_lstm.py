#!/usr/share/python3

# Imports

import os
import argparse

import pickle as pkl
import numpy as np

import config_parser as cp
import config_dataset_bm as cdb
import pose_formatting as pf
import prepare_lstm as pl
import tools

# Functions

def iterate_state(params, step=1):
    params.state += step
    with open('{}_params.pkl'.format(params.basename), 'wb') as fdump:
        pkl.dump(params, fdump)

def train_test_lstm(config_file, init_state=None):
    """
    Manager function for running a full experiment. Takes
    a YAML configuration file as input and executes all
    necessary steps to produce the output.
    """

    ##### STATE 0: no params #####
    print('State 0: reading parameters.')

    # Read the configuration file and start processing the data
    params = cp.read_params(config_file)

    # Initialize the state if required
    if (init_state):
        params.state = init_state
    elif not hasattr(params, 'state'):
        params.state = 0
    
    if (params.state >= 1):
        with open('{}_params.pkl'.format(params.basename), 'rb') as fload:
            params = pkl.load(fload)
    else:
        iterate_state(params)


    ##### STATE 1: params acquired, no db_params #####
    print('State 1: reading database parameters.')

    # Set up the dataset
    db_params = cdb.config_dataset_bm(params.dataset)
    if (params.state < 2):
        with open('{}_db_params.pkl'.format(params.basename), 'wb') \
                as fdump:
            pkl.dump(db_params, fdump)
        iterate_state(params)
    else:
        with open('{}_db_params.pkl'.format(params.basename), 'rb') \
                as fload:
            db_params = pkl.load(fload)
    

    ##### STATE 2: db_params acquired, no features computed #####
    print('State 2: checking features.')

    if (params.state < 3):
        # If not already done, then drop the features in a .pkl file,
        # after computing them based on the poses.
        pf.extract_poses_wrapper(params, db_params)
        with open('{}_db_params.pkl'.format(params.basename), 'wb') \
                as fdump:
            pkl.dump(db_params, fdump)
        iterate_state(params)


    ##### STATE 3: features computed, no train/test done #####
    s1 = 'training' if params.train else ''
    s2 = 'testing' if params.test else ''
    sl = ' and ' if (params.train and params.test) else ''
    print('State 3: executing [{}]' \
            .format(s1+sl+s2))

    # Set up paths and splits
    params.paths.training_root = params.paths.training
    params.paths.testing_root = params.paths.testing
    splits = db_params.splits
    params.reuse.features = True

    # Loop over all splits to do training & testing
    accuracy_all = 0
    feats = []
    for i, s in enumerate(splits):
        print("\nAt split #{}: {}" \
                .format(i, s.msg))
        # Set up parameters and paths
        tri = s.training
        print(s)
        print(s.tri)
        tr_clips = db_params.clips[tri]
        params.paths.training = os.path.join( \
                params.paths.training_root, s.name)
        params.paths.testing = os.path.join( \
                params.paths.testing_root, s.name)
        tools.check_paths(params.paths.training, 'create')
        tools.check_paths(params.paths.testing, 'create')

        # TODO I'm dropping this in-between state, it
        # doesn't make much sense -> moved to state 4
        # Feature retrieval
        #if params.state < 3.5:
        #    for j, c in enumerate(tr_clips):
        #        print("Loading features for clip #{} out of {}." \
        #                .format(j, len(tr_clips)))
        #        feats.append(tools.load_features(c, params))
        #    iterate_state(params, step=0.5) 

        # LSTM training
        if params.train:
            for j, c in enumerate(tr_clips):
                print("Loading features for clip #{} out of {}." \
                        .format(j, len(tr_clips)))
                feats.append(tools.load_features(c, params))
            
            step = 2
            orig_idx = 0

            # Note: feats is a list of numpy arrays and so is
            #   train_data.
            train_data[orig_idx], train_label[orig_idx] = \
                    pl.prepare_lstm(feats, db_params.annotation[tri],\
                    step, orig_idx)

            # TODO: check the following lines
            # We only select the part we need and flatten it
            train_data = train_data[0].flatten()
            train_label = train_label[0].flatten()
            feats.clear()

        # LSTM testing
        if params.test:
            tsi = s.testing
            ts_clips = db_params.clips(tsi)

            for j, c in enumerate(ts_clips):
                print("Testing clip #{} out of {}." \
                        .format(j, len(ts_clips)))
                feats.append(np.array( \
                        tools.load_features(c, params)))

            step = 2
            orig_idx = 0
            test_data[orig_idx], test_label[orig_idx] = \
                    pl.prepare_lstm(feats, db_params \
                    .annotation[tsi], step, orig_idx)

            # TODO: these also need checking
            test_data = test_data[0].flatten()
            test_label = test_label[0].flatten()
            feats.clear()

            if params.state < 4:
                with open(os.path.join(params.paths.training, \
                        'dataLSTM.pkl'), 'wb') as fdump:
                    pkl.dump([train_data, train_label, test_data, \
                            test_label], fdump)
                train_data.clear()
                test_data.clear()
                train_label.clear()
                test_label.clear()

            # TODO how to call action_lstm/main.py?

            # Compute statistics over results
            if params.stats:
                results = pkl.load(os.path.join( \
                        params.paths.training,
                        'lstm_res_att_late.pkl'))
                test_label = results["target"].transpose() \
                        .astype(np.float)
                classes = results["classes"].transpose()+1
                probs = np.squeeze(results["probs"])
                accuracy = tools.compute_accuracy( \
                        classes, test_label+1)
                acccuracy_all = accuracy_all + accuracy
                conf_mat = conf_mat_multi(classes, test_label+1, \
                        db_params.num.classes)
                with open(os.path.join(params.paths.testing, \
                        'results_long.pkl', 'wb')) as fdump:
                    pkl.dump([accuracy, conf_mat, classes, probs], \
                            fdump)

    print("\nTotal accuracy: {}".format(accuracy_all/len(splits)))

# Driver code

if __name__ == '__main__':
    parser = argparse.ArgumentParser('''
        Test and/or train the model with data for a specific config.    
    ''')
    parser.add_argument('config', help='the configuration file (YAML format)')
    parser.add_argument('--start_state', '-s', type=int, default=0, help='the initial state (see config for more details)')

    args = parser.parse_args()

    print('Start state is set to: {}.\nAre you sure you wish to proceed? [y/N]'\
            .format(args.start_state))
    ans = input().lower()
    if (ans != 'y'):
        print('Aborting.')
    else:
        train_test_lstm(args.config, init_state=args.start_state)





