#!/usr/bin/python

# Imports

import os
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
from utils import AverageMeter, accuracy, unsort, calculate_video_results
from dataset import pose_Data

# Functions

def unpack_params(fname, attr=None):
	"""
	Reads a pickle file of parameters for the system. If an attribute
	is given, only the selected subset of parameters is returned.
	"""
	with open(fname, 'rb') as fload:
		params_raw = pkl.load(fload)
		if (attr):
			return params_raw[attr]
		else:
			return params_raw


def unpack_data(fname, trdx=0, tsdx=1, trlx=2, tslx=3):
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


def get_data_loaders(fname, params):
	"""
	Process data from a pickle file all the way to a PyTorch dataloader
	format.
	"""
	# Read from disk
	train_data, test_data, train_label, test_label = unpack_data(fname)

	# These two are empty by default, edit to update
	train_mask = []
	test_mask = []

	# Format data
	train_dataset = pose_data(train_data, train_label, \
			params.max_length, train_mask, 0)
	# TODO the last argument is not zero here, why?
	test_dataset = pose_data(test_data, test_label, \
			params.max_length, test_mask, params.max_length)
	
	# Instantiate PyTorch loaders
	train_loader = torch.utils.data.DataLoader( \
			train_dataset, batch_size=params.n_batch, shuffle=True, \
			num_workers = params.workers, pin_memory=True)
	val_loader = torch.utils.data.DataLoader( \
			test_dataset, batch_size=params.n_batch, shuffle=False, \
			num_workers = params.workers, pin_memory=True)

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


def get_crit_opt(params):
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
			momentum=params.momentum, weight_decau=params.weight_decay)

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
	
	# Loop through training input
    mark_time = time.time()
	for i, (data, length, target) in enumerate(train_loader):

		# loading time
		data_time.update(time.time()-mark_time)

		# Setup GPU acceleration
		if params.use_gpu:
			data = data.cuda(async=True)
			length = length.cuda(async=True)
			target = target.cuda(async=True)

		# Sort according to length, keep the permutation index
		length, perm_idx = length.sort(0, descending=True)
		



# TODO: should this be taken care of using optim.step() instead?
def adjust_learning_rate(optimizer, epoch, params):
    """
	Sets the learning rate to the initial LR decayed by dec_amount
	every freq epochs.
	"""

	# Check if the epoch calls for LR decay
    if (epoch+1)%freq == 0:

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

	# Loop over all (remaining) epochs to train the model
	for epoch in tqdm(range(params.start_epoch, params.num_epochs)):
		
		# check for an update to the optimizer's LR
		adjust_learning_rate(optimizer, epoch, params)

		# train the model for one epoch
		train_core(data_loaders[0], model, criterion, optimizer, \
				epoch, params)

		# run a validation round
		(prec1, probs, test_out, target) = \
				val_wrapper(data_loaders[1], model, criterion, params)

		# check performance and save checkpoint if necessary
		if (prec1 > best_prec1):
			best_prec1 = prec1
			with open(os.path.join(params.outdir, 'lstm_res_max.pkl') \
					'wb') as fdump:
				payload = {'target': target, \
						'classes': test_out, 'probs': probs}
				pkl.dump(payload, fdump)

def val_wrapper():
	pass




















