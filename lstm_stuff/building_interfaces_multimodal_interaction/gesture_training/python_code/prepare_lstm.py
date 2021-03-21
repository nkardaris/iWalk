#!/usr/share/python3

# Imports

import numpy as np

# Functions

def simple_deltas(data, request_dd=False, \
		filt1=np.array([-0.7488, -0.3744, 0, 0.3744, 0.7488]), \
		filt2 = np.array([-0.375, 0, 0.375])):

    """
    BLASR delta computation.

    Input should be a numpy array.
    """

    cols, lines = data.shape

    # TODO this is odd
    if True: #(cols > lines):   -> always transposing, why?
        data = data.transpose()
        cols, lines = data.shape
        rever = True
    else:
        rever = False

    delta = np.zeros(data.shape)
    ddelta = np.zeros(data.shape)

    for i in range(2, lines-2):
        for j in range(cols):
            delta[j, i] = np.dot(filt1, data[j, i-2:i+3])

    if (not request_dd):
        feats = np.concatenate((data, delta))

    else:
        for i in range(3, lines-3):
            for j in range(cols):
                ddelta[j, i] = np.dot(filt2, delta[j, i-1:i+2])
        feats = np.concatenate((data, delta, ddelta))

    if (rever):
        feats = feats.transpose()

    return feats


def prepare_lstm(data, label, step, feat_type):
    """
    Function that sets up the LSTM training data for use by the model.

	Inputs:
		data: a list of numpy arrays
		label: a list or numpy array of integers
		step: an integer
		feat_type: an integer, to act as an index of data
                    If it is None, then all data are processed
	Outputs:
		train_data: the data to be used for training
		train_labels: the labels for each data batch
    """
    train_data = []
    train_labels = []

    if not feat_type:
        fts = list(range(len(data[0])))
    elif isinstance(feat_type, int):
        fts = [feat_type]
    else:
        fts = feat_type

    for f in fts:
        for i, d in enumerate(data):

            deltas = simple_deltas(d[f])

            td_idxs = slice(0, deltas.shape[0], step)
            train_data.append(deltas[td_idxs, :])
            train_labels.append(label[i]) # why -1? -> DROPPED IT

    print('DEBUG')
    print('Index-looping: {}'.format(fts))
    print(len(train_data))
    print([train_data[i].shape for i in range(10)])
    
    print('Extended debug:')
    for x in range(3):
        print(data[x][0])
        print(data[x][1])


    return train_data, np.array(train_labels)





