#!/usr/bin/python

from __future__ import print_function
from __future__ import division
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import time
import os
import copy
import tqdm
import pickle
import argparse
from skimage import io
import traceback

# extra import
from pytorch_memlab import MemReporter

# local import
import tools
#import ghostnet

print("--- VERIFYING INSTALLATION ---")
print("PyTorch Version: ",torch.__version__)
print("Torchvision Version: ",torchvision.__version__)
print("Number of GPUs available: {}".format(torch.cuda.device_count()))
print("cuDNN backend is: {}".format('on' if torch.backends.cudnn.enabled else 'off'))
#if torch.backends.cudnn.enabled:
#    print('Disabling cuDNN...')
#    torch.backends.cudnn.enabled = False
print("--- VERIFICATION DONE ---")


# Classes

class WindowDataset(torch.utils.data.Dataset):
    """
    Class to wrap the functionalities of a dataset
    from the iWalk project in rolling windows.
    """
    
    def __init__(self, split_idx, param_dict, mode, winlen, wingap=None, transform=None, rest_fact=0.00):
        """
        Initialize the dataset entry. Should be able to
        load all necessary aspects of all video clips with
        their associated actions becoming frame labels.
        
        Param dictionary can be the db params from the
        housekeeping modules.
        """
        
        possible_modes = ['train', 'test']
        assert mode in possible_modes, \
                'Dataset got mode: {}, but expected one of {}' \
                .format(mode, possible_modes)

        if mode == possible_modes[-1]:
            rest_fact = 0.0
        assert rest_fact >= 0.0 and rest_fact < 0.5, \
                'Clip restriction factor should be in [0.0, 0.5], but got {}' \
                .format(rest_fact)

        self.params = param_dict
        self.transform = transform
        self.mode = mode
        self.winlen = winlen
        self.wingap = self.winlen
        self.rest_fact = rest_fact
        if wingap is not None:
            self.wingap = wingap
        self.clip_ids = self.params['splits'][split_idx][mode+'ing']
        self.clip_lens = []
        clids = []
        for n, i in enumerate(self.clip_ids):
            clip = self.params['clips'][i]

            nframes = clip['endFrame'] - clip['startFrame'] + 1
            clip_cut = int(nframes * self.rest_fact)
            if (nframes - 2*clip_cut < winlen):
                print('Clip frames for window length depleted! Tried removing {}*2 from {}' \
                    .format(clip_cut, nframes))
                continue

            clip['startFrame'] += clip_cut
            clip['endFrame'] -= clip_cut

            clip_len = int(clip['endFrame'] - clip['startFrame'] + 1 - (self.winlen - self.wingap)) // self.wingap
            self.params['clips'][i]['num_samps'] = clip_len
            if clip_len == 0:
                continue
            self.clip_lens.append(clip_len)
            clids.append(i)

        self.clip_ids = clids
        self.clip_lens[0] -= 1  # IMPORTANT DETAIL: indexing starts at 0!
        self.cs = np.cumsum(self.clip_lens)
        self.total = self.cs[-1] + 1 # side effect of above indexing fix
        self.clip_lens[0] += 1 # restore length semantics


    def __len__(self):
        return self.total


    def idx2coords(self, elem):
        # sanity check
        if elem >= len(self):
            print("Attempting to access OOB element {} from a dataset with {} entries!" \
                    .format(elem, len(self)))
            raise ValueError
        
        # setup the search structure and find the clip number
        b = np.searchsorted(self.cs, elem)

        # find exact coordinates
        if b == 0:  # if first clip, local = global
            r1 = elem
        else:   # else get the local index wrt to previous bin
            r1 = elem - self.cs[b-1] - 1
            # the -1 above is another side effect of the indexing problem in the constructor

        clid = self.clip_ids[b] # get clip index for specific mode -> clip_ids goes from bins to param clip index
        r2 = r1*self.wingap + self.params['clips'][clid]['startFrame']  # convert to absolute local frame number
        
        res = (clid, int(r2)) # (clip_num, local idx)

        return res


    def get_clip_class(self, clip):
        """
        Get class label for a specific clip
        """
        if clip > len(self.clip_lens):
            print("Attempting to get frame indices for OOB clip {} out of {}!" \
                    .format(clip, len(self.clip_lens)))
            raise ValueError

        clid = self.clip_ids[clip]
        return self.params['clips'][clid]['class_label']


    def load_img(self, clip, frame):
        """
        Load image from disk
        """
        fpath = self.params['clips'][clip]['frames'].format(frame)
        try:
            img = io.imread(fpath)
            return img
        except FileNotFoundError:
            print(clip)
            print(frame)
            print(fpath)
            raise FileNotFoundError

    def get_clip(self, idx):
        """
        Get a reference to a specific clip
        """
        clid = self.clip_ids[idx]
        return self.params['clips'][clid]


    def get_clip_frame(self, clip, frame):
        """
        Get a single frame sample from a specific clip/frame pair
        """
        clid = self.clip_ids[clip]
        img = self.load_img(clid, frame)
        if self.transform:
            img = self.transform(img)
        sample = {'frame': img, 'label': self.params['clips'][clid]['class_label'], 'dbg': (clip, frame)}
        return sample


    def __getitem__(self, idx):
        """
        All inputs in idx are GLOBAL indices, must be converted
        before use!
        """
        clip, frame = self.idx2coords(idx)

        imgs = []
        for i in range(frame, frame+self.winlen):
            img = self.load_img(clip, frame)
            if self.transform:
                img = self.transform(img)
            imgs.append(img.unsqueeze(0))

        img_tensor = torch.cat(imgs, dim=0)

        # the output batch should be a dictionary containing:
        #   'frames': batch_size * window_size * <img_dims> - Tensor
        #   'label': batch_size - Tensor
        #   'dbg': batch_size - list of tuples
        sample = {'frames': img_tensor, 'label': self.params['clips'][clip]['class_label'], 'dbg': (clip, frame)}
        return sample


class FusionModel(torch.nn.Module):
    """
    Model that concatenates and then fuses feature vectors over a rolling window.
    """
    def __init__(self, model_core, winlen, num_classes):
        """
        Given a core model, run it on sequential frames and glue the results
        together via an FC output layer.
        """
        super(FusionModel, self).__init__()

        self.core = model_core
        self.glue_sz = self.core.fc.out_features*winlen
        self.glue = nn.Linear(self.glue_sz, num_classes)
        self.num_classes = num_classes
        # TODO I think this is not required for CrossEntropyLoss
        #self.lsm = nn.LogSoftmax(dim=0)     # TODO is the dimension correct?

        torch.nn.init.normal_(self.glue.weight)    # TODO this initialization might be a bit dumb

    def get_cur_device(self):
        return next(self.parameters()).device
    
    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs) 
        self.core.to(*args, **kwargs)
        return self

    def forward(self, data_in):
        """
        data_in is a list of 4D volumes:
            data_in: win_len x [batch_sz * <img_dims>]
        """
        feat_vecs = []
        for vol in data_in:
            feat_vecs.append(self.core(vol))

        feat_tens = torch.cat(feat_vecs, dim=1)
        guess = self.glue(feat_tens)
        #preds = self.lsm(guess)
        return guess #preds



# Functions

def set_parameter_requires_grad(model, feature_extracting):
    """
    Disables gradients for frozen layers
    """
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


def setup_fusion_model(num_glue, buffer_sz, num_classes, feature_extract, use_pretrained=True):
    """
    Set up the fusion model, with a ResNet18 core modified to give a feature vector output,
    concatenated over a frame window to feed into the fusion layers of a fusion model.
    """
    print('Setting up core model with:\n{} outputs and feature extraction {}' \
            .format(num_glue, 'enabled' if feature_extract else 'disabled'))

    model_core = models.resnet18(pretrained=use_pretrained)
    set_parameter_requires_grad(model_core, feature_extract)
    num_ftrs = model_core.fc.in_features
    model_core.fc = nn.Linear(num_ftrs, num_glue)
    input_size = 224

    model_fus = FusionModel(model_core, buffer_sz, num_classes)


    ## GhostNet invocation - needs more work if it is to be used!
    #bsd = copy.deepcopy(model_cores[0].state_dict())
    #bnk = [k for k in bsd.keys() if 'bn' in k)]
    #for k in bnk:
    #    del bsd[k]

    #gn = ghostnet.ghostnet18()
    #gn.fc = nn.Linear(num_ftrs, num_glue)
    #gn.load_state_dict(bsd)
    #print(gn)
    #raise Exception

    return model_fus, input_size


def debug_zone(ds_dict, split_info, device, model, optimizer):
    """
    Function to replace training manager train logic for debugging
    purposes, do not enable unless that's your intention.
    """

    reporter = MemReporter()

    print('Training dataset')
    print(len(ds_dict['train']))
    
    doi = ds_dict['train']

    for s in doi:
        print('An example of dataset frames bundle')
        print(s['frames'].shape)
        break

    sampler = get_weighted_sampler(split_info, doi)
    dbg_dl = torch.utils.data.DataLoader(doi, batch_size=25, sampler=sampler, num_workers=4) 
 
    batch = []
    lim = 4
    for i, b in enumerate(dbg_dl):
        batch = b
        if i == lim:
            break

    model = torch.load('resnet/resnet_fw_10_200.pt')
    model.to(device)
    model.eval()
    batch_list = []
    for i in range(batch['frames'].shape[1]):
        idx = torch.tensor([i])
        sel_raw = torch.index_select(batch['frames'], 1, idx)
        sel = sel_raw.squeeze(dim=1)    # kill time dimension
        batch_list.append(sel.to(device))
    outputs = model(batch_list)
    preds = torch.argmax(outputs.cpu(), dim=1)

    print('Model predictions: {}'.format(preds))
    print('Expected labels: {}'.format(batch['label']))

    raise Exception

    print('Batch frames shape: {}'.format(batch['frames'].shape))
    print('Batch labels shape: {}'.format(batch['label'].shape))

    model.train()

    #with torch.no_grad():


    ### TODO this is what's happening:
    # the following block runs with no errors
    # this means that the fusion cores are working fine
    # SO WHY IS THE FUSION MODEL NOT WORKING?!?!?!?!?!

    
    for batch in tqdm.tqdm(dbg_dl):

        optimizer.zero_grad()
        with torch.set_grad_enabled(True):
            with torch.autograd.set_detect_anomaly(True):
                #preds = model(batch['frames'].to(device))
                #res = torch.max(preds, dim=1)
                #print('Network results: {}'.format(res))
                #print('Groundtruth labels: {}'.format(batch['label']))

                batch_list = []
                for i in range(batch['frames'].shape[1]):
                    idx = torch.tensor([i])
                    sel_raw = torch.index_select(batch['frames'], 1, idx)
                    sel = sel_raw.squeeze(dim=1)    # kill time dimension
                    batch_list.append(sel.to(device))

                dump = model(batch_list)
                print('FWD - Done')
                loss = torch.nn.MSELoss()
                tar = torch.rand(dump.shape, requires_grad=True)

                #print('Model dump / random target:\n{}\n\n{}'.format(dump, tar))

                br = loss(dump.detach().cpu(), tar)
                print('LOSS - Done')
                br.backward() 
                print('BWD - Done')
                optimizer.step()
                print('OPT - Done')

    raise Exception


def get_weighted_sampler(split_info, dataset, replacement=True):
    """
    Returns a sampler object for balanced sampling in a given dataset
    """
    num_labels = len(split_info['classes'])
    num_cnts = np.zeros(num_labels)
    for idx in dataset.clip_ids:
        c = split_info['clips'][idx]
        num_cnts[c['class_label']] += c['num_samps']
    
    weights = 1. / num_cnts
    weights_all = []
    for idx in dataset.clip_ids:
        c = split_info['clips'][idx]
        w = weights[c['class_label']]
        for i in range(c['num_samps']):
            weights_all.append(w)

    dl_sampler = torch.utils.data.WeightedRandomSampler(weights_all, len(weights_all), replacement=replacement)
    return dl_sampler


def training_manager(model, train_params, optimizer,  criterion, split_info, device, input_size):
    """
    Function that takes as input a clip information and a model
    architecture instance to train & evaluate and then executes it all.
    """

    # Set up data loading
    data_transforms = {
        'train': transforms.Compose([
            transforms.ToPILImage(),
            #transforms.RandomResizedCrop(input_size),
            transforms.Resize(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomGrayscale(p=0.25),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(input_size),
            #transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    ds_dict = {mode: WindowDataset(train_params['split_idx'], split_info, mode, \
            train_params['winlen'], train_params['wingap'], data_transforms[mode], train_params['restriction']) \
            for mode in ['train', 'test']}

    print(model)
    # Interrupts execution flow - *ONLY* enable for debugging
    #debug_zone(ds_dict, split_info, device, model, optimizer)

    if train_params['use_sampler']:
        # TODO: should there be two samplers or one?
        dl_samplers = {mode: get_weighted_sampler(split_info, ds_dict[mode]) for mode in ['train', 'test']}
        dl_dict = {x: torch.utils.data.DataLoader(ds_dict[x], \
                batch_size=train_params['batch_size'], \
                sampler=dl_samplers[x], num_workers=4) \
                for x in ['train', 'test']}
    else:
        dl_dict = {x: torch.utils.data.DataLoader(ds_dict[x], \
                batch_size=train_params['batch_size'], \
                shuffle=True, num_workers=4) \
                for x in ['train', 'test']}

    accs = []
    best_loss = np.infty
    best_model_sd = {}
    for epoch in tqdm.tqdm(range(train_params['num_epochs'])):

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for batch in dl_dict[phase]:
                frames = batch['frames']
                labels = batch['label']
                clip, frame_num = batch['dbg']

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=='train'):
                    with torch.autograd.set_detect_anomaly(True):

                        # we need to *NOT* do index selections in .forward() calls
                        # so we split everything up here instead
                        frame_list = []
                        for i in range(frames.shape[1]):
                            idx = torch.tensor([i])
                            sel_raw = torch.index_select(frames, 1, idx)
                            sel = sel_raw.squeeze(dim=1)    # kill time dimension
                            frame_list.append(sel.to(device))

                        if torch.any(frames.isnan()):
                            print('Found NaN in frame_list!!!')
                            raise ValueError

                        outputs = model(frame_list)

                        if torch.any(outputs.isnan()):
                            print('Found NaN in outputs!!!')
                            raise ValueError

                        # This might change for average pooling in the output!
                        #_, preds = torch.max(outputs, 1)
                        #print("Outputs: {}, labels: {}".format(outputs.shape, labels.shape))

                        ## TODO implicitly this is using CrossEntropyLoss (dimensions etc.)
                        ## MSELoss diverges!! Does this need further investigation?
                        #print('Outputs / labels:\n{}\n\n{}'.format(outputs, labels))
                        outs = outputs.cpu()
                        #print('Output shape and dtype: {}, {}'.format(outs.shape, outs.dtype))
                        lab = labels.long()
                        #print('Label shape and dtype: {}, {}'.format(lab.shape, lab.dtype))

                        # for MSELoss, one-hot encoding is necessary
                        #lab = torch.nn.functional.one_hot(labels.long(), outs.shape[1]).float()
                        #lab.requires_grad=True
                        loss = criterion(outs, lab)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()
                            #print('Backward training step DONE')

                        running_loss += loss.item()
                        _, preds = torch.max(outputs.detach().cpu(), 1)
                        running_corrects += torch.sum(preds==labels.data)

            epoch_loss = running_loss/len(dl_dict[phase].dataset)
            epoch_acc = running_corrects.double()/len(dl_dict[phase].dataset)

            if phase == 'train':
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_model_sd = copy.deepcopy(model.state_dict())

            accs.append(epoch_acc)

            print('--- STATS ---')
            print('[{} @ epoch {}] Loss: {} / Acc: {}' \
                    .format(phase, epoch, epoch_loss, epoch_acc))

    return accs, best_model_sd


def hw_model_setup(model_params, opt_params, device_id, verbose=False):
    """
    Sets up the model and gets it to work with the available hardware
    """

    # Detect if we have a GPU available
    device = torch.device("cuda:{}".format(device_id) if torch.cuda.is_available() else "cpu")

    # Initialize the fine-tuning model for this run
    model_ft, input_size = setup_fusion_model(
            model_params['num_glue'],
            model_params['buffer_sz'],
            model_params['num_classes'],
            model_params['feature_extract'],
            model_params['use_pretrained']
            )

    # Print the model we just instantiated
    if verbose:
        print(model_ft)

    # Send the model to GPU
    model_ft = model_ft.to(device)

    # Gather the parameters to be optimized/updated in this run. If we are
    #  finetuning we will be updating all parameters. However, if we are
    #  doing feature extract method, we will only update the parameters
    #  that we have just initialized, i.e. the parameters with requires_grad
    #  is True.
    params_to_update = model_ft.parameters()
    print("Params to learn:")
    if model_params['feature_extract']:
        print('With feature extraction:')
        params_to_update = []
        for name,param in model_ft.named_parameters():
            if param.requires_grad == True:
                params_to_update.append(param)
                print("\t",name)
    else:
        print('Without feature extraction:')
        for name,param in model_ft.named_parameters():
            if param.requires_grad == True:
                print("\t",name)

    # Observe that all parameters are being optimized
    optimizer_ft = optim.SGD(params_to_update, lr=opt_params['lr'], momentum=opt_params['momentum'])

    # Setup the loss function
    criterion = nn.CrossEntropyLoss()

    return device, model_ft, input_size, optimizer_ft, criterion


def execute(model_params, train_params, opt_params, split_info, outdir, device_id):

    """
    Setting up parameters
    """
    # Set everything up
    device, model_ft, input_size, optimizer_ft, criterion = hw_model_setup(model_params, opt_params, device_id)

    # Do the work
    accs, best_model_sd = training_manager(model_ft, train_params, optimizer_ft, criterion, split_info, device, input_size)

    # Save stuff to disk
    model_file = os.path.join(outdir, model_params['name']+'.pt')
    model_ft.load_state_dict(best_model_sd)
    torch.save(model_ft, model_file)

    accuracy_file = os.path.join(outdir, model_params['name']+'_accuracies.pkl')
    with open(accuracy_file, 'wb') as fdump:
        pickle.dump({'accuracy_history': accs}, fdump)


### Driver code

def main(args):
    
    model_params = {
            'name': args.model_name,
            'num_classes': args.num_classes,
            'feature_extract': args.feature_extract,
            'use_pretrained': not args.use_default_init,
            'buffer_sz': args.winlen,
            'num_glue': args.fusion_glue_sz
            }

    opt_params = {
            'lr': args.learning_rate,
            'momentum': args.momentum
            }

    train_params = {
            'split_idx': args.split_idx,
            'batch_size': args.batch_size,
            'num_epochs': args.num_epochs,
            'winlen': args.winlen,
            'wingap': args.wingap,
            'use_sampler': not args.no_sampler_balancing,
            'restriction': args.restriction
            }

    split_info = {}
    with open(args.db_params_path, 'rb') as fload:
        split_info = pickle.load(fload)

    if not args.output_path:
        args.output_path = args.model_name

    if not os.path.isdir(args.output_path):
        os.mkdir(args.output_path)

    execute(model_params, train_params, opt_params, split_info, args.output_path, args.device_id)


if __name__=='__main__':
    #train_main()
    #infer_main()

    parser = argparse.ArgumentParser(description="""
    This script trains a torchvision model and saves the weights to disk.
    """)

    parser.add_argument('db_params_path', help='path to pickle file of the database params (clip info etc.)')
    parser.add_argument('model_name', help='model to be used')
    parser.add_argument('num_classes', type=int, help='number of output classes for the model')
    parser.add_argument('device_id', type=int, help='the GPU device on which to run')
    parser.add_argument('num_epochs', type=int, help='the number of epochs to train for')
    parser.add_argument('winlen', type=int, help='the number of frames per window (also the model\'s buffer memory size)')
    #parser.add_argument('fusion_buffer_sz', type=int, help='buffer depth in the fusion model')
    parser.add_argument('fusion_glue_sz', type=int, help='resnet output size in the fusion model')

    parser.add_argument('--wingap', '-w', type=int, help='the difference between window starts [default: same as winlen]')
    parser.add_argument('--feature_extract', '-e', action='store_false', help='set this switch to fine-tune all layers')
    parser.add_argument('--use_default_init', '-u', action='store_true', help='set to use default weight inits instead of the pretrained model')
    parser.add_argument('--no_sampler_balancing', '-n', action='store_true', help='disable weighted sampling')
    parser.add_argument('--output_path', '-o', help='optional destination directory path for the model and accuracy log')
    parser.add_argument('--split_idx', '-x', type=int, default=0, help='set the split index to train/test on [default: 0]')
    parser.add_argument('--batch_size', '-b', type=int, default=128, help='set the batch size [default: 128]')
    parser.add_argument('--learning_rate', '-l', type=float, default=1e-3, help='initial learning rate [default: 0.001]')
    parser.add_argument('--momentum', '-m', type=float, default=0.9, help='the momentum parameter for SGD [default: 0.9]')
    parser.add_argument('--restriction', '-r', type=float, default=0.0, help='ratio of frames to trim from clips\' start and finish [default: 0.0]')

    parser.set_defaults(feature_extract=True, use_default_init=False, no_sampler_balancing=False)

    args = parser.parse_args()

    main(args)
