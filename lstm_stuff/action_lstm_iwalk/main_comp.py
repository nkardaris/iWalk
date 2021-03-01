#!/usr/bin/python

# Imports

import os
import yaml
import time
import argparse

import munch
import numpy as np
import pickle as pkl
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.nn.functional as F

from model_max import LSTMPredictor
# TODO these don't seem to work very well
from utils import AverageMeter, accuracy, unsort, calculate_video_results
from dataset import pose_data

# Functions

def unpack_params(fname, attrs=None):
    """
    Reads a pickle or YAML file of parameters for the system. If an attribute
    is given, only the selected subset of parameters is returned.
    """
    # Read data depending on format
    params_raw = ''
    _, ext = os.path.splitext(fname)
    if ext.lower() in ['.yaml', '.yml']:
        with open(fname, 'r') as fload:
            params_raw = yaml.load(fload, Loader=yaml.SafeLoader)
    elif ext.lower() in ['.pkl', '.pickle']:
        with open(fname, 'rb') as fload:
            params_raw = pkl.load(fload)
    else:
        print('Unknown file extension: {}, expected a YAML or pickle file.' \
                .format(ext))
        raise IOError

    # Select subset if required
    if (isinstance(attrs, str)):
        params = params_raw[attrs]
    elif (isinstance(attrs, list)):
        params = params_raw
        for a in attrs:
            params = params[a]
    else:
        params = params_raw

    # Return with GPU flag
    ret = munch.Munch.fromDict(params)
    ret.use_gpu = torch.cuda.is_available()
    return ret


def unpack_data(fname, trdx=0, trlx=1, tsdx=2, tslx=3):
    """
    Reads a pickle file containing train/test data. It is expected
    that the data is stored in a list-like format, with training
    data index, test data index, training label index and testing label
    index as given by the arguments.
    """
    with open(fname, 'rb') as fload:
        data_raw = pkl.load(fload)
        return data_raw[trdx], data_raw[tsdx], data_raw[trlx], \
                data_raw[tslx]


def get_data_loaders(params):
    """
    Process data from a pickle file all the way to a PyTorch dataloader
    format.
    """
    # Read from disk
    train_data, test_data, train_label, test_label = \
            unpack_data(params.data_file)

    # These two are empty by default, edit to update
    train_mask = []
    test_mask = []

    # Format data
    train_dataset = pose_data(train_data, train_label, \
            params.max_length, train_mask, 0)
    test_dataset = pose_data(test_data, test_label, \
            params.max_length, test_mask, params.max_length)

    # Instantiate PyTorch loaders
    train_loader = torch.utils.data.DataLoader( \
            train_dataset, batch_size=params.n_batch, shuffle=True, \
            num_workers = params.workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader( \
            test_dataset, batch_size=params.n_batch, shuffle=False, \
            num_workers = params.workers, pin_memory=True)


    #print('DATA SZS')
    #print(len(train_data))
    #print(train_data[0].shape)
    #print(len(train_dataset))
    #print([train_dataset[i][0].shape for i in range(len(train_dataset)) if i<5])
    #print(len(train_loader))
    #print([tl.shape for i, (tl,_,_) in enumerate(train_loader) if i<2])


    return [train_loader, val_loader]


def get_model(params):
    """
    Set up a model based on params and return it.
    """
    model = LSTMPredictor(params.feat_dim, params.n_hidden, \
            params.n_class, params.max_length, params.n_batch)
    if params.use_gpu:
        model = model.cuda()
        model = nn.DataParallel(model, device_ids=None)

    return model


def get_crit_opt(train_dataset, model, params):
    """
    Set up the loss functions and optimizers used for the model's
    operation based on the parameter values
    """
    crit = getattr(nn, params.loss_type)( \
    weight=torch.tensor(train_dataset.weights).float())
    if params.use_gpu:
        crit = crit.cuda()

    opt = getattr(torch.optim, params.opt)( \
            model.parameters(), params.learning_rate, \
            momentum=params.momentum, weight_decay=params.weight_decay)

    return crit, opt


def train_core(train_loader, model, criterion, optimizer, \
        epoch, params):
    """
    Function responsible for training the model for exactly one epoch.
    """

    # Set up statistics aggregators
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # Switch model to train mode
    model.train()

    # Loop through training input - data_in.shape = (256, 100)
    mark_time = time.time()
    for i, (data_in, length, target) in enumerate(train_loader):

        # loading time
        data_time.update(time.time()-mark_time)

        # Setup GPU acceleration
        if params.use_gpu:
            data_in = data_in.cuda(async=True)
            length = length.cuda(async=True)
            target = target.cuda(async=True)

        # Sort input according to length, keep the permutation index
        length, perm_idx = length.sort(0, descending=True)
        data_in = data_in[perm_idx]
        target = target[perm_idx]

        # Get output
        output = model(data_in, length)
        loss = criterion(output, target)
        if torch.isnan(loss):
            asd = 0

        # DEBUG
        #_, pred = output.topk(1, 1, True, True)
        #print(target[0])

        # Accuracy stat update
        prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
        losses.update(loss.data, data_in.size(0))
        top1.update(prec1[0], data_in.size(0))
        top5.update(prec5[0], data_in.size(0))

        # Gradient computation and SGD stepping
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), \
                params.grad_clip)
        optimizer.step()

        # Time stats update
        batch_time.update(time.time() - mark_time)
        mark_time = time.time()

        if (hasattr(params, 'print_freq')):
            if i % params.print_freq == 0:
                print('\nTraining @ epoch: {}, batch #{}/{}' \
                        .format(epoch, i, len(train_loader)))
                print('Statistics [current / average]')
                print('==============================')
                print('Loss values [{:.4f} / {:.4f}]' \
                        .format(losses.val, losses.avg))
                print('Prec-1 values [{:.3f} / {:.3f}]' \
                        .format(top1.val, top1.avg))
                print('Prec-5 values [{:.3f} / {:.3f}]\n' \
                        .format(top5.val, top5.avg))



# TODO: should this be taken care of using optim.step() instead?
def adjust_learning_rate(optimizer, epoch, params):
    """
    Sets the learning rate to the initial LR decayed by dec_amount
    every freq epochs.
    """

    # Check if the epoch calls for LR decay
    if (epoch+1)%params.lr_dec_freq == 0:

        # Compute new LR
        lr = params.learning_rate * \
                (params.lr_decay**((epoch+1)/params.lr_dec_freq))

        # Update the optimizer to hold the new information
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


def train_wrapper(params, model, criterion, optimizer, data_loaders):
    """
    A manager function for training the model through multiple epochs.
    """

    # Set cudnn benchmarking for optimization of the model
    if (hasattr(params, 'benchmark') \
            and params.benchmark):
        cudnn.benchmark = True

    best_prec1 = -100
    # Loop over all (remaining) epochs to train the model
    # TODO I changed the semantics of num_epochs
    for epoch in tqdm(range(params.start_epoch, \
            params.start_epoch+params.num_epochs)):

        # check for an update to the optimizer's LR
        adjust_learning_rate(optimizer, epoch, params)

        # train the model for one epoch
        train_core(data_loaders[0], model, criterion, optimizer, \
                epoch, params)

        # run a validation round
        (prec1, probs, test_out, target) = \
                validate(data_loaders[1], model, criterion, params)

        # check performance and save checkpoint if necessary
        if (prec1 > best_prec1):
            best_prec1 = prec1
            with open(os.path.join(params.outdir, params.test_name, \
                    'lstm_res_max.pkl'), 'wb') as fdump:
                payload = {u'target': target, \
                        u'classes': test_out, u'probs': probs}
                pkl.dump(payload, fdump)
            torch.save({ \
                'epoch': epoch+1, \
                'arch': params.archname, \
                'state_dict': model.state_dict(), \
                'best_prec1': best_prec1, \
                'optimizer': optimizer.state_dict(), \
            }, os.path.join(params.outdir, \
                params.test_name, 'checkpoint_avg_best.pth'))


def validate(val_loader, model, criterion, params):
    """
    Function for running a validation cycle of a model with some
    test data from the validation loader.
    """

    # Set up stat aggregators
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # Switch model to evaluation mode
    model.eval()

    # Loop through all test data
    mark_time = time.time()
    with torch.no_grad():	# disable gradients

        # Set up structures
        probs = []
        test_out = []
        output_buf = []
        prev_vid_id = ''
        prev_tar = ''
        test_results = {'results': {}}

        # Loop through the data, one video at a time
        for i,(data_in, length, target, video) in enumerate(val_loader):

            # GPU acceleration
            if params.use_gpu:
                data_in = data_in.cuda(async=True)
                length = length.cuda(async=True)
                target = target.cuda(async=True)

            # Sort input based on length
            length, perm_idx = length.sort(0, descending=True)
            data_in = data_in[perm_idx]
            target = target[perm_idx]

            # Get output
            output = model(data_in, length)
            loss = criterion(output, target)
            output = unsort(output, perm_idx)
            target = unsort(target, perm_idx)
            output = F.softmax(output)

            # Now the output needs to be post-processed, to get a
            # structured per-video view of the model's results

            # Loop through output to update the test_results variable
            # Basically just structures all scores per video in dicts
            for j in range(output.size(0)):
                if (i != 0 or j != 0) and video[j] != prev_vid_id:
                    # test_results is changed internally
                    calculate_video_results(output_buf, prev_vid_id, \
                            prev_tar, test_results, 1)
                    output_buf = []
                output_buf.append(output[j].data.cpu())
                prev_tar = target[j]
                prev_vid_id = video[j]

            # Update losses
            losses.update(loss.data, data_in.size(0))

            # Time measurement
            batch_time.update(time.time() - mark_time)
            mark_time = time.time()

        # TODO: why is this call here?
        calculate_video_results(output_buf, prev_vid_id, prev_tar, \
                test_results, 1)

        # Collect all per-video outputs in tensors
        new_output = []
        new_target = []
        for j in range(len(test_results['results'])):
            new_target.append(test_results['results'] \
                    [j][0]['target'].item())
            new_output.append(test_results['results'] \
                    [j][0]['aver_scores'].numpy())

        new_target = torch.tensor(new_target)
        new_output = torch.tensor(np.asarray(new_output))

        # Update accuracy statistics
        prec1, prec5 = accuracy(new_output, new_target, topk=(1, 5))
        top1.update(prec1[0], new_target.size(0))
        top5.update(prec5[0], new_target.size(0))

        # Set up the return variables
        _, pred = new_output.topk(1, 1, True, True)
        probs.append(new_output.cpu().numpy())
        test_out.append(pred.cpu().numpy())

        # Print an update
        print('\nTest #{}/{}'.format(i, len(val_loader)))
        print('Statistics [current / average]')
        print('==============================')
        print('Loss values [{:.4f} / {:.4f}]' \
                .format(losses.val, losses.avg))
        print('Prec-1 values [{:.3f} / {:.3f}]' \
                .format(top1.val, top1.avg))
        print('Prec-5 values [{:.3f} / {:.3f}]\n' \
                .format(top5.val, top5.avg))


        return (top1.avg, probs, test_out, new_target.numpy())

def execute_session(params):
    """
    This function takes care of executing an entire train/val
    session based on the given parameters.
    """

    # Set up
    data_loaders = get_data_loaders(params)
    model = get_model(params)
    crit, opt = get_crit_opt(data_loaders[0].dataset, model, params)

    # Execute
    train_wrapper(params, model, crit, opt, data_loaders)


# Driver code

def main(args):
    params_file = args.params
    root_attrs = args.root_attrs
    
    params = unpack_params(params_file, attrs=root_attrs)

    execute_session(params)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("""
        Run train/val on the LSTM model.
    """)
    parser.add_argument('params', help='path to parameter YAML file')
    parser.add_argument('--root_attrs', '-r', nargs='+', help='YAML tree path to model parameters')
    args = parser.parse_args()

    main(args)


