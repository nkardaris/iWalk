#!/usr/share/python3

# Imports

import os

import pickle as pkl
import numpy as np

import config_parser as cp
import config_dataset_bm as cdb
import pose_formatting as pf
import prepare_lstm as pl
import tools

# Functions

def run_online_exp(config_file, init_state=None):
    """
    Manager function for running a full experiment. Takes
    a YAML configuration file as input and executes all
    necessary steps to produce the output.
    """

    # Initialize the state if required
    if (init_state):
        params.state = init_state

    # Read the configuration file and start processing the data
    params = cp.config_parser(config_file)
    pkl.dump(params, '{}_params.pkl'.format(params.basename))

    # Set up the dataset
    db_params = cdb.config_dataset_bm(params.dataset)
    pkl.dump(db_params, '{}_db_params.pkl'.format(params.basename))
    
    if (params.state < 1):
        pf.extract_poses_wrapper(params, db_params)
    
    # Set up paths and splits
    params.paths.training_root = params.paths.training
    params.paths.testing_root = params.paths.testing
    splits = db_params.splits
    params.reuse.features = True

    # Loop over all splits to do training & testing
    acc_all = 0
    feats = []
    for i, s in enumerate(splits):
        print("\nAt split #{}: {}" \
                .format(i, s.msg))
        tri = s.training
        tr_clips = db_params.clips[tri]
        params.paths.training = os.path.join( \
                params.paths.training_root, s.name)
        params.paths.testing = os.path.join( \
                params.paths.testing_root, s.name)
        tools.check_paths(params.paths.training, 'create')
        tools.check_paths(params.paths.testing, 'create')

        # Feature retrieval
        if params.state < 3:
            for j, c in enumerate(tr_clips):
                print("Loading features for clip #{} out of {}." \
                        .format(j, len(tr_clips)))
                feats.append(np.array(tools.load_features(c, params)))
            
        # LSTM training
        if params.state < 4:
            step = 2
            orig_idx = 0
            train_data[orig_idx], train_label[orig_idx] = \
                    pl.prepare_lstm(feats, db_params.annotation[tri],\
                    step, orig_idx)

            # TODO what is happening here
            train_data = train_data[0]
            train_label = train_label[0]
            feats.clear()
        
        # LSTM testing
        if params.test:
            tsi = s.testing
            ts_clips = db_params.clips(tsi)

            if params.state < 5:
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

                test_data = test_data[0]
                test_label = test_label[0]

                feats.clear()

                if params.state < 4:
                    pkl.dump([train_data, train_label, test_data, \
                            test_label], os.path.join( \
                            params.paths.training, 'dataLSTM.pkl')
                    train_data.clear()
                    test_data.clear()
                    train_label.clear()
                    test_label.clear()

                # TODO how to call action_lstm/main.py?

                if params.state >= 5:
                    results = pkl.load(os.path.join( \
                            params.paths.training,
                            'lstm_res_att_late.pkl')
                    test_label = results["target"].transpose() \
                            .astype(np.float)
                    classes = results["classes"].transpose()+1
                    probs = np.squeeze(results["probs"])
                    accuracy = tools.compute_accuracy( \
                            classes, test_label+1)
                    acccuracy_all = accuracy_all + accuracy
                    conf_mat = conf_mat_multi(classes, test_label+1, \
                            db_params.num.classes)
                    pkl.dump([accuracy, conf_mat, classes, probs], \
                            os.path.join(params.paths.testing, \
                            'results_long.pkl')
        print("\nTotal accuracy: {}".format(accuracy_all/len(splits)))

# Driver code




















