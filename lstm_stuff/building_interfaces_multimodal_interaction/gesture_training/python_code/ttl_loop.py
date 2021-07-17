#!/usr/share/python3

# Imports

import os
import argparse
import subprocess
import yaml
import copy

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
        pkl.dump(params, fdump, protocol=2)

def list_flatten(data, cat_axis=0, flat_ord='C'):
    """
    Take an input list of numpy arrays, then concatenate and flatten
    them based on the remaining arguments.
    """
    data_all = np.concatenate(tuple(data), axis=cat_axis)
    return data_all.flatten(order=flat_ord)

def train_test_lstm(config_file, init_state=None, fresh_run=False):
    """
    Manager function for running a full experiment. Takes
    a YAML configuration file as input and executes all
    necessary steps to produce the output.
    """

    ##### STATE 0: no params #####
    print('\n\nState 0: reading parameters.\n')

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
        if (init_state):
            params.state = init_state
    else:
        iterate_state(params)


    ##### STATE 1: params acquired, no db_params #####
    print('\n\nState 1: reading database parameters.\n')

    # Set up the dataset
    if (params.state < 2):
        back_up = copy.copy(params.dataset['training'])
        for pp in params.dataset['subjects']:
            params.dataset['testing'] = [pp]
            params.dataset['training'] = copy.copy(back_up)
            tar = params.dataset['training'].index(pp)
            del params.dataset['training'][tar]

            db_params = cdb.config_dataset_bm(params.dataset)
            with open('looper/{}_db_params.pkl'.format(params.basename+'_'+pp), 'wb') \
                    as fdump:
                pkl.dump(db_params, fdump, protocol=2)
            iterate_state(params)
    else:
        with open('{}_db_params.pkl'.format(params.basename), 'rb') \
                as fload:
            db_params = pkl.load(fload)
    
    raise Exception

    ##### STATE 2: db_params acquired, no features computed #####
    print('\n\nState 2: checking features.\n')

    if (params.state < 3 and fresh_run):
        # If not already done, then drop the features in a .pkl file,
        # after computing them based on the poses.
        pf.extract_poses_wrapper(params, db_params)
        
        # Save db_params again (not necessary)
        #with open('{}_db_params.pkl'.format(params.basename), 'wb') \
        #        as fdump:
        #    pkl.dump(db_params, fdump)
        iterate_state(params)


    ##### STATE 3: features computed, no train/test done #####
    s1 = 'training' if params.train else ''
    s2 = 'testing' if params.test else ''
    sl = ' and ' if (params.train and params.test) else ''
    print('\n\nState 3: executing [{}]\n' \
            .format(s1+sl+s2))

    # Set up paths and splits
    params.paths.training_root = params.paths.training
    params.paths.testing_root = params.paths.testing
    splits = db_params.splits
    params.reuse.features = True
    
    # Loop over all splits to do training & testing
    accuracy_all = 0
    feats = []
    train_data = []
    train_label = []
    test_data = []
    test_label = []
    print(splits)
    for i, s in enumerate(splits):
        print("\nAt split {} out of {}: {}" \
                .format(i+1, len(splits), s.msg))
        # TODO I'm dropping this in-between state, it
        # doesn't make much sense -> moved to state 4
        # Feature retrieval
        #if params.state < 3.5:
        #    for j, c in enumerate(tr_clips):
        #        print("Loading features for clip #{} out of {}." \
        #                .format(j, len(tr_clips)))
        #        feats.append(tools.load_features(c, params))
        #    iterate_state(params, step=0.5) 

        params.paths.split_training = os.path.join( \
                params.paths.training_root, s.name)
        params.paths.split_testing = os.path.join( \
                params.paths.testing_root, s.name)
        tools.check_paths(params.paths.split_training, 'create')
        tools.check_paths(params.paths.split_testing, 'create')

        # LSTM training
        if params.train:
            # Set up parameters and paths
            tri = s.training
            tr_clips = [db_params.clips[tr_cl_id] \
                for tr_cl_id in tri]
        
            print("Loading features for {} clips." \
                    .format(len(tr_clips)))
            for j, c in enumerate(tr_clips):
                #print("Loading features for clip #{} out of {}." \
                        #.format(j+1, len(tr_clips)))
                feats.append(tools.load_features(c, params))
            
            step = 2
            orig_idx = None # means get everything

            # Note: feats is a list of numpy arrays and so is
            #   train_data.
            labels = [db_params.annotation[tr_cl_id] \
                    for tr_cl_id in tri]
            train_data, train_label = \
                    pl.prepare_lstm(feats, labels, step, orig_idx)

            # TODO: check the following lines (C/R-major flattening?)
            # Flatten everything
            #train_data = list_flatten(train_data)
            #train_data = [t.flatten() for t in train_data]
            feats.clear()

        # LSTM testing
        if params.test:
            tsi = s.testing
            if (len(tsi) > 0):
                ts_clips = [db_params.clips[test_cl_id] \
                        for test_cl_id in tsi]

                for j, c in enumerate(ts_clips):
                    print("Testing clip #{} out of {}." \
                            .format(j+1, len(ts_clips)))
                    feats.append(np.array( \
                            tools.load_features(c, params)))

                step = 2
                orig_idx = 0
                labels = [db_params.annotation[ts_cl_id] \
                        for ts_cl_id in tsi]
                test_data, test_label = \
                        pl.prepare_lstm(feats, labels, step, orig_idx)

                # TODO: these also need checking
                #test_data = list_flatten(test_data)
                #test_data = [t.flatten() for t in test_data]
                feats.clear()


        ##### STATE 4: store train/test data #####
        print('\n\nState 4: storing training & testing data.\n')
        if params.state < 4:
            with open(os.path.join(params.paths.split_training, \
                    'dataLSTM.pkl'), 'wb') as fdump:
                print('Storing data at: {}' \
                        .format(os.path.join(params.paths.split_training, \
                        'dataLSTM.pkl')))
                pkl.dump((train_data, train_label, test_data, \
                        test_label), fdump, protocol=2)
            #train_data.clear()
            #test_data.clear()
            #train_label.clear()
            #test_label.clear()
            if (i == len(splits)-1):
                iterate_state(params)
        else:   # this probably never gets called?
            with open(os.path.join(params.paths.split_training, \
                    'dataLSTM.pkl'), 'rb') as fload:
                train_data, train_label, test_data, test_label = \
                        pkl.load(fload)

        if params.model_exec:
            # Preprare the environment for the LSTM
            params.model.test_name = s.name
            params.model.data_file = os.path.join(params.paths.split_training, 'dataLSTM.pkl')
            tools.check_paths(os.path.join(params.model.outdir, s.name), 'create')

            # TODO how to call action_lstm/main.py?
            temp_fname = 'params_temp.yaml'
            with open(temp_fname, 'w') as ftemp:
                yaml.dump(params, ftemp)
            cmd = 'python2 ~/iWalk/lstm_stuff/action_lstm_iwalk/main_comp.py  {} -r model' \
                    .format(temp_fname)
            subprocess.call(cmd, shell=True)
            os.remove(temp_fname)

        # Compute statistics over results
        if params.stats:
            print('Computing statistics')
            results = {}
            with open(os.path.join(params.model.outdir, s.name, \
                    'lstm_res_max.pkl'), 'rb') as fload:
                # WARNING: encoding latin1 is required for some elements
                # pickled in Python2, including numpy arrays!
                results = pkl.load(fload, encoding='latin1')

            test_label = results["target"].transpose() \
                    .astype(np.float)
            #classes = results["classes"].transpose()+1
            classes = np.array(results["classes"])+1
            probs = np.squeeze(results["probs"])
            accuracy = tools.compute_accuracy( \
                    classes, test_label+1)
            print('--- RESULT DUMP ---')
            print(classes.squeeze())
            print(test_label+1)
            print(classes-test_label-1)
            print('-------------------')

            accuracy_all += accuracy
            conf_mat = tools.conf_matrix(test_label+1, \
                    classes, len(db_params.classes))
            print('Storing test results at: {}' \
                    .format(os.path.join(params.paths.split_testing, \
                    'results_long.pkl')))
            with open(os.path.join(params.paths.split_testing, \
                    'results_long.pkl'), 'wb') as fdump:
                pkl.dump([accuracy, conf_mat, classes, probs], \
                        fdump, protocol=2)

    # --- end for s in splits ---

    print("\nTotal accuracy: {}".format(accuracy_all/len(splits)))

# Driver code

if __name__ == '__main__':
    parser = argparse.ArgumentParser('''
        Test and/or train the model with data for a specific config.    
    ''')
    parser.add_argument('config', help='the configuration file (YAML format)')
    parser.add_argument('--start_state', '-s', type=int, default=0, help='the initial state (see config for more details)')
    parser.add_argument('--fresh_run', '-f', action='store_true', help='set this switch if no features have been computed')
    parser.set_defaults(fresh_run=False)

    args = parser.parse_args()

    print('Start state is set to: {}.\nAre you sure you wish to proceed? [y/N]'\
            .format(args.start_state))
    ans = input().lower()
    if (ans != 'y'):
        print('Aborting.')
    else:
        train_test_lstm(args.config, init_state=args.start_state, fresh_run=args.fresh_run)





