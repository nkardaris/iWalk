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
#import multiprocessing as mp
import copy
import tqdm
import pickle
import argparse
from skimage import io
import traceback
from collections import OrderedDict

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

        # this is where we fix the paths of the clip OpenPose data
        self.infer_pose_files()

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

            clip_len = self.calc_num_samps(clip)
            clip['num_samps'] = clip_len
            if clip_len == 0:
                continue
            self.clip_lens.append(clip_len)
            clids.append(i)

        self.clip_ids = clids

        #print("DATASET INITIALLY CONTAINS: {} clips, {} clip_lens" \
        #        .format(len(self.clip_ids), len(self.clip_lens)))
        #print(self.clip_ids)
        #print("--------------")
        #print(self.clip_lens)

        # now prune NaN poses and add pose data to each frame in the clips
        self.update_cloner()
    
        #print("DATASET NOW CONTAINS: {} clips, {} clip_lens" \
        #        .format(len(self.clip_ids), len(self.clip_lens)))
        #print(self.clip_ids)
        #print("--------------")
        #print(self.clip_lens)

        #raise Exception

        self.clip_lens[0] -= 1  # IMPORTANT DETAIL: indexing starts at 0!
        self.cs = np.cumsum(self.clip_lens)
        self.total = self.cs[-1] + 1 # side effect of above indexing fix
        self.clip_lens[0] += 1 # restore length semantics

    
    def calc_num_samps(self, clip):
        return int(clip['endFrame'] - clip['startFrame'] + 1 - (self.winlen - self.wingap)) // self.wingap

    
    def get_class_dist(self):
        """
        Returns a list of counts for clip class labels
        """
        cnts = OrderedDict()
        for c in self.clip_ids:
            label = self.params['clips'][c]['class_label']
            if label in cnts.keys():
                cnts[label] += 1
            else:
                cnts[label] = 0
        return cnts


    def __len__(self):
        return self.total


    def crop_out(self, frame, poi, crop_sz):
        """
        Returns crop-outs from a frame, centered around pixels of interest,
        of size crop_sz.
        """
        
        print("Don't call this yet please!")
        raise NotImplementedError
        
        #limx, limy = *frame.shape[1:]  # frame shape was: C * <img_sz>
        crops = []
        for i in range(poi.shape[0]):
            idx = poi[i, :]
            coords = []
            pad_sz = []

            # assuming same crop_sz for all points
            for j in range(crop_sz.shape[0]):
                cur_pad = [
                    crop_sz[j]/2-idx[j]+1,
                    # HERE
                ]
                coords[i] = slice(
                    max(idx[j] - crop_sz[j]/2, 0),
                    max(idx[j] + crop_sz[j]/2, limx))
            
            #crops.append(np.pad(frame[*coords[i]], () mode='edge'))



    def infer_pose_files(self):
        """
        Figure out where the pose data are stored.
        """
        for c in self.params['clips']:
            fname = os.path.split(c['rosbag'])[-1]
            c['rosbag'] = os.path.join(self.params['new_csv_root'], fname)


    def update_with_poses(self, cutoff_rate, interpolation, idcs=[0, 4, 7]):
        """
        Run through all the clips of interest. Then, load the relevant features from OpenPose.
        If more than 1-cutoff_rate of the relevant data contain NaNs, return None. Otherwise,
        run an interpolation scheme to fill in missing values (if any), and return the final
        feature matrix, one row for each frame, total rows equal to clip_length.

        [ https://www.researchgate.net/figure/An-example-of-the-skeleton-representation-obtained-using-the-OpenPose-library-a-shows_fig1_326111194 ]
        [ https://github.com/ArtificialShane/OpenPose/blob/master/doc/output.md ]
        We chose the following for our feature points:
            0. nose - anchor point!
            
            4. right wrist
            7. left wrist
        """

        # Because many clips are associated with the same file, avoid
        # unnecessarily reloading it for no reason. Note that this works
        # only because clips are processed sequentially, so a buffer of
        # length one is sufficient.
        last_file = None
        data = None
        slices = [slice(i*3, i*3+2) for i in idcs]
        for n, clid in enumerate(self.clip_ids):
            c = self.params['clips'][clid]
            feat_file = c['rosbag']
            if feat_file != last_file:
                data = tools.import_data(feat_file)

            # TODO figure out how to select (and possibly normalize) appropriate data
            beg = int(c['startFrame'])
            end = int(c['endFrame'])

            # data shape is: num_frames * feature_dimension
            # we want: num_frames * num_feats * 2
            doi = data[beg:end, slices[1:]]
            doi = doi.reshape((doi.shape[0], len(slices)-1, 2))

            # check NaN entries
            nan_cnt = np.sum(np.isnan(doi[f]).any() for f in range(doi.shape[0]))
            nan_rate = nan_cnt / doi.shape[0]
            if nan_rate > cutoff_rate:
                c['features'] = None
                del self.clip_ids[n]
                continue

            if nan_cnt > 0:
                doi = self.interpolate_missing(doi)
                if not doi:
                    c['features'] = None
                    del self.clip_ids[n]
                    continue   

            anchor = data[beg:end, slices[0]].reshape(doi.shape[0], 1, 2)
            doi -= anchor

            ## TODO: Maybe these are interesting?
            #angles = np.arctan2(doi.reshape(somehow))
            #dists = np.linalg.norm(doi)

            c['features'] = doi


    def look_for_num(self, data, where, start, step=1, dist=None):
        """
        Look for non-NaN value in data along first dimension at where.
        Return the index where it is found.
        """
        loop = range(start+1, data.shape[0], step) if step > 0 else range(start-1, -1, step)
        if dist is not None:
            loop = range(start+1, min(start+dist,data.shape[0]), step) if step > 0 else range(start-1, max(start-dist-1,-1), step)
            
        for i in loop:
            if not np.isnan(data[i][where]).any():
                # if the search is successful, return the first index where it worked
                return i
        
        # if the search failed failed
        return None


    def update_cloner(self, cutoff_rate=0.9, idcs=[0,4,7]):
        # TODO: propagate cutoff_rate and idcs up the call chain to make them configurable
        """
        Find an entry that has no NaNs as a starting point, then keep updating
        entries forward through time, overwriting NaNs whenever they are found.
        """
        zoh_cnt = 0
        fail_cnts = [0, 0]
        total = len(self.clip_ids)

        last_file = None
        data = None

        # WARNING: specific to current OpenPose output format!!!
        slices = [slice(i*3, i*3+2) for i in idcs]

        # WARNING: clip_ids and clip_lens will become garbage after this loop!
        clids = []
        for n, clid in enumerate(self.clip_ids):
            c = self.params['clips'][clid]
            #print("Filling in clip {} : [{} - {}]" \
            #    .format(clid, c['startFrame'], c['endFrame']))

            feat_file = c['rosbag']
            if feat_file != last_file:
                print("Data is being imported from: {}".format(feat_file))
                data = tools.import_data(feat_file)
                last_file = feat_file

            # TODO figure out how to select (and possibly normalize) appropriate data
            beg = int(c['startFrame'])
            end = int(c['endFrame'])

            # data shape is: num_frames * detection_dimension
            # we want: num_frames * num_feats * feature_dimension
            doi = np.concatenate([data[beg:end, s] for s in slices], axis=1)
            doi = doi.reshape((doi.shape[0], len(slices), 2))

            ground = 0
            esc_flag = False
            while (np.isnan(doi[ground,...]).any()):
                ground += 1
                # if we ran out of data for this clip, drop it
                if ground == doi.shape[0]:
                    #print("FAIL TYPE 1")
                    fail_cnts[0] += 1
                    c['features'] = None
                    esc_flag = True
                    break

            if esc_flag:
                continue

            new_len = doi.shape[0] - ground

            # check NaN entries
            nan_cnt = np.sum(np.isnan(doi[f]).any() for f in range(ground, ground+new_len-1))
            nan_rate = (nan_cnt+ground-1) / doi.shape[0]  # skipped entries had NaNs too!
            if nan_rate > cutoff_rate:
                #print("FAIL TYPE 2")
                fail_cnts[1] += 1
                c['features'] = None
                continue

            if nan_cnt > 0:
                #print("Applying ZOH...")
                zoh_cnt += 1
                self.clone_missing(doi, ground)

            # deltas contains temporal differnces
            # these have to be in shape: frames * [feat_num x feat_dims]
            # no need to drop the anchor point here
            # first diff is extended to before ground if possible
            deltas = np.zeros((new_len, *doi.shape[1:]))
            if ground > 0:
                # backwards ZOH
                patch = np.where( \
                        np.isnan(doi[ground-1,...]), \
                        doi[ground,...], \
                        doi[ground-1,...])
                deltas[0,...] = doi[ground,...]-patch

            deltas[1:,...] = doi[ground+1:,...]-doi[ground:-1,...]

            deltas = deltas.reshape((deltas.shape[0], -1))

            anchors = doi[:,0:1,...]  # one anchor point per frame, use 0:1
            #doi = (doi-anchor)[ground:,1:,...]    # the 1: drops the anchor point!
            doi = (doi-anchors)[ground:,1:,...]   # the 1: drops the anchor point!

            ## TODO: Maybe these are interesting?
            #angles = np.arctan2(doi.reshape(somehow))
            #dists = np.linalg.norm(doi)
            
            doi = doi.reshape((doi.shape[0], -1))
            tot_feats = np.concatenate([doi, deltas], axis=1)

            #print("Shapes: DOI / DELTAS / FEATS:")
            #print(doi.shape)
            #print(deltas.shape)
            #print(tot_feats.shape)
            #raise Exception

            # normalize to zero-mean/unit-variance
            norm_feats = (tot_feats - np.mean(tot_feats))/np.std(tot_feats)

            c['features'] = norm_feats 
            c['startFrame'] += ground
            c['num_samps'] = self.calc_num_samps(c)
            clids.append(clid)

            if np.isnan(c['features']).any():
                print("Features are still corrupt! Aborting.")
                raise ValueError

            #print("Done with clip {} : [{} - {}] @ {} < {}/{}" \
            #    .format(clid, c['startFrame'], c['endFrame'], ground, \
            #    c['features'].shape, self.params['clips'][clid]['features'].shape))


        # WARNING: need to do some housekeeping here
        # update clip_ids
        self.clip_ids = clids
        # clip_lens is now out of sync with clip_ids, so update it accordingly
        self.clip_lens = [self.params['clips'][clid]['num_samps'] for clid in self.clip_ids]

        print("Done with features, stats are: ZOH {}, FAIL1 {}, FAIL2 {}, TOTAL {}" \
                .format(zoh_cnt, fail_cnts[0], fail_cnts[1], total))

        # return the feature size expected to be the input of a torch.nn layer using the features
        return tot_feats.shape[-1]


    def clone_missing(self, clip_data, ground):
        """
        Performs const interpolation in forward temporal direction.
        WARNING: operates in-place on clip data
        """
        last_valid = clip_data[ground,...]  # no NaNs here

        for i in range(ground+1, clip_data.shape[0]):
            cur_tar = np.isnan(clip_data[i,...])
            if cur_tar.any():
                clip_data[i,...] = np.where(cur_tar, last_valid, clip_data[i,...])
            last_valid = clip_data[i,...]


    def interpolate_missing(self, data_volume, interp):
        """
        Given a data volume of dimensions:
            num_frames * num_joints * 2
        that might contain NaN entries, interpolate them along dim=0,
        meaning we interpolate each joint temporally, independently
        of the others.
        """
        assert data_volume.shape[0] > 2, \
            "Only two frames in the window is a little too restrictive"

        # if there are missing values in the bootstrap try fixing them twice, but not more
        last = data_volume[0,...]
        check = data_volume[1,...]
        if np.isnan(last).any():
            self.look_for_num(data_volume, np.isnan(last), 0, dist=3)
            last = np.where(np.isnan(last), check)
            

            if np.isnan(last).any():
                last = np.where(np.isnan(last), after)
                if np.isnan(last).any():
                    return None

        # now interpolate
        for i in range(1, data_volume.shape[0]-1):
            after = data_volume[i+1,...]
            cur = data_volume[i,...]

            # TODO: fix this to use the lookup function
            if np.isnan(cur).any():
                idx = np.where(np.isnan(cur))
                vals_last = last[idx]
                vals_next = after[idx]
                if np.isnan(vals_next).any():
                    pass
                    
            last = cur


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
        feats = []
        for n, i in enumerate(range(frame, frame+self.winlen)):
            img = self.load_img(clip, frame)
            if self.transform:
                img = self.transform(img)
            imgs.append(img.unsqueeze(0))
            try:
                feats.append(
                        torch.from_numpy(
                            np.expand_dims(
                                self.params['clips'][clip]['features'][n, :].squeeze(),
                                axis=0)).float())
            except KeyError:
                print("Data from clip: {} / {} / {}".format(clip, n, i))
                print(self.params['clips'][clip])
                raise KeyError

        img_tensor = torch.cat(imgs, dim=0).float()
        feat_tensor = torch.Tensor(torch.cat(feats, dim=0))

        # the output batch should be a dictionary containing:
        #   'frames': batch_size * window_size * <img_dims> - Tensor
        #   'features': batch_size * window_size * <feat_dims> - Tensor
        #   'label': batch_size - Tensor
        #   'dbg': batch_size - list of tuples
        sample = {'frames': img_tensor, 'features': feat_tensor, 'label': self.params['clips'][clip]['class_label'], 'dbg': (clip, frame)}
        return sample


class FusionModel(torch.nn.Module):
    """
    Model that concatenates and then fuses feature vectors over a rolling window.
    """
    def __init__(self, model_core, winlen, num_classes, feat_sz_in, feat_sz_out=10):
        """
        Given a core model, run it on sequential frames and glue the results
        together via an FC output layer.
        """
        super(FusionModel, self).__init__()

        self.core = model_core
        self.glue_sz = self.core.fc.out_features*winlen

        # Note that input to glue is now compounded!
        self.glue = nn.Linear(self.glue_sz + winlen*feat_sz_out, num_classes)
        #self.glue = nn.Linear(self.glue_sz, num_classes)
        self.num_classes = num_classes

        self.feat_layer = nn.Sequential(
            nn.Linear(feat_sz_in, feat_sz_out),
            nn.ReLU()
        )

        # TODO I think this is not required for CrossEntropyLoss
        #self.lsm = nn.LogSoftmax(dim=0)     # TODO is the dimension correct?

        for lw in [self.glue.weight, self.feat_layer[0].weight]:
            torch.nn.init.normal_(lw)    # TODO this initialization might be a bit dumb

    def get_cur_device(self):
        return next(self.parameters()).device
    
    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs) 
        self.core.to(*args, **kwargs)
        return self

    def forward(self, data_in, feats_in):
        """
        data_in is a list of 4D volumes:
            data_in: win_len x [batch_sz * <img_dims>]
        feats_in is a list of 2D volumes:
            feats_in: win_len x [batch_sz * <feat_dims>]

        Old but thread:
            https://discuss.pytorch.org/t/runtime-error-cuda-error-cublas-status-execution-failed-when-calling-cublassgemm/80115
        """

        try:
            for f in feats_in:
                if torch.isnan(f).any():
                    print("Feature input contains NaN!!!")
                    raise ValueError

            feat_vecs = []
            for vol in data_in:
                feat_vecs.append(self.core(vol))

            feat_tens = torch.cat(feat_vecs, dim=1)

            #print("Expected: {}, got: {}".format(self.feat_layer[0].in_features, [f.shape for f in feats_in]))

            # open pose stuff here
            feats_out = torch.cat([self.feat_layer(f) for f in feats_in], dim=1)

            # just concatenate them with the visual features and pray
            feats_total = torch.cat([feat_tens, feats_out], dim=1)

            guess = self.glue(feats_total)
            #guess = self.glue(feat_tens)
            #preds = self.lsm(guess)
            return guess #preds
        except:
            print("ERROR: forward() has failed!")

            #print("\n--- RAW DATA ---")
            #for vol in data_in:
            #    print(vol)
            #for f in feats_in:
            #    print(f)
            #print("----------------")

            print("\nInput shapes:")
            print("Core volumes:")
            for vol in data_in:
                print(vol.shape)
            print("\nPose features:")
            for f in feats_in:
                print(f.shape)

            for name, param in self.named_parameters():
                if param.requires_grad == True:
                    print("{} avg param vals: {}" \
                            .format(name, torch.mean(param.data)))

            raise Exception



# Functions

def set_parameter_requires_grad(model, feature_extracting):
    """
    Disables gradients for frozen layers
    """
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


def setup_fusion_model(num_glue, buffer_sz, feat_sz_in, num_classes, feature_extract, use_pretrained=True):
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

    model_fus = FusionModel(model_core, buffer_sz, num_classes, feat_sz_in)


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
        #print('An example of dataset frames bundle')
        #print(s['frames'].shape)
        clid = s['dbg'][0]
        clip = split_info['clips'][clid]
        print('Clip rosbag attr: {}'.format(clip['rosbag']))
        break

    raise Exception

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


def blend_clip_idcs(split_info, split_idx, class_weighted=True, val_ratio=0.2):
    """
    Used to change the leave-one-out logic.
    The point is to take the given train/test clip indices
    and shuffle them at random, rather than based on a subject.

    To create a balanced testing representation, clips are shuffled
    with respect to the test set when class_weighted is True.


    val_ratio=0.05 runs for some reason, 0.2 does *NOT* (crashes with repro error)
    """
    clips_total = split_info['splits'][split_idx]['training'] \
            + split_info['splits'][split_idx]['testing']

    print("Labels are: {}".format(split_info['classes']))

    weights = None
    if (class_weighted):
        cl_idcs = []
        for cl in split_info['classes']:
            idcs = [i for i in range(len(clips_total)) \
                    if split_info['clips'][clips_total[i]]['class_label'] == cl]
            cl_idcs.append(idcs)
        cl_ws = 1. / np.array([len(idcs) for idcs in cl_idcs])
        weights = np.zeros(len(clips_total), dtype=np.float)
        for idcs, clw in zip(cl_idcs, cl_ws):
            weights[idcs] = clw
        weights /= np.sum(weights)

    val_sz = int(val_ratio * len(clips_total))
    test_samples = np.sort(np.random.choice(clips_total, size=val_sz, replace=False, p=weights))
    train_samples = [c for c in clips_total if c not in test_samples]

    return train_samples, test_samples.squeeze().tolist()




def training_manager(model, train_params, optimizer,  criterion, split_info, device, input_size):
    """
    Function that takes as input a clip information and a model
    architecture instance to train & evaluate and then executes it all.
    """

    # Set up data loading
    data_transforms = {
        'train': transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    if train_params['blend_sets']:
        train_samps, test_samps = blend_clip_idcs(split_info, train_params['split_idx'])
        

        #print("This is the testing set before blending: {} - {}".format(split_info['splits'][train_params['split_idx']]['testing'], \
        #        type(split_info['splits'][train_params['split_idx']]['testing'])))

        split_info['splits'][train_params['split_idx']]['training'] = train_samps
        split_info['splits'][train_params['split_idx']]['testing'] = test_samps

        #print("This is the testing set after blending: {} - {}".format(split_info['splits'][train_params['split_idx']]['testing'], \
        #        type(split_info['splits'][train_params['split_idx']]['testing'])))

        print("Dataset has been blended! Currently at a:\n{} - {} train-val split" \
                .format(len(train_samps), len(test_samps)))

        ds_dict = {mode: WindowDataset(train_params['split_idx'], split_info, mode, \
            train_params['winlen'], train_params['wingap'], data_transforms['test'], train_params['restriction']) \
            for mode in ['train', 'test']}
    else:
        ds_dict = {mode: WindowDataset(train_params['split_idx'], split_info, mode, \
            train_params['winlen'], train_params['wingap'], data_transforms['test'], train_params['restriction']) \
            for mode in ['train', 'test']}

    print(model)
    # Interrupts execution flow - *ONLY* enable for debugging
    #debug_zone(ds_dict, split_info, device, model, optimizer)

    train_class_dist = ds_dict['train'].get_class_dist()
    print("Training class label distribution: {}".format(train_class_dist))
    test_class_dist = ds_dict['test'].get_class_dist()
    print("Testing class label distribution: {}".format(test_class_dist))

    if train_params['use_sampler']:
        # WARNING: when samples are pruned, the test loader can run out of samples for a class!
        if (len(train_class_dist) != len(test_class_dist)):
            train_sampler = get_weighted_sampler(split_info, ds_dict['train'])
            dl_dict = {}
            dl_dict['train'] = train_dl = torch.utils.data.DataLoader(ds_dict['train'], \
                batch_size=train_params['batch_size'], \
                sampler=train_sampler, num_workers=4)
            dl_dict['test'] = torch.utils.data.DataLoader(ds_dict['test'], \
                batch_size=train_params['batch_size'], \
                shuffle=True, num_workers=4)
        else:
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
                feats = batch['features']
                clip, frame_num = batch['dbg']

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=='train'):
                    with torch.autograd.set_detect_anomaly(True):

                        # we need to *NOT* do index selections in .forward() calls
                        # so we split everything up here instead
                        frame_list = []
                        feat_list = []
                        for i in range(frames.shape[1]):
                            idx = torch.tensor([i])
                            sel_raw = torch.index_select(frames, 1, idx)
                            sel = sel_raw.squeeze(dim=1)    # kill time dimension
                            frame_list.append(sel.to(device))

                            fraw = torch.index_select(feats, 1, idx)
                            fel = fraw.squeeze(dim=1)
                            feat_list.append(fel.to(device))

                        if torch.any(frames.isnan()):
                            print('Found NaN in frame_list!!!')
                            raise ValueError

                        outputs = model(frame_list, feat_list)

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
                            try:
                                loss.backward()
                            except:
                                print("Backward raw failure")
                                for name, param in model.named_parameters():
                                    if param.requires_grad == True:
                                        print("{} avg weight vals: {}" \
                                                .format(name, \
                                                torch.mean(param.data)))
                                raise Exception
                            try:
                                optimizer.step()
                            except:
                                print("Optimizer step failure")
                                for name, param in model.named_parameters():
                                    if param.requires_grad == True:
                                        print("{} avg weight vals: {}" \
                                                .format(name, \
                                                torch.mean(param.data)))
                                raise Exception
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


    ## DEBUGGING ##
    #model_ft = None
    #input_size = 224
    #optimizer_ft = None
    #criterion = None

    # Initialize the fine-tuning model for this run
    model_ft, input_size = setup_fusion_model(
            model_params['num_glue'],
            model_params['buffer_sz'],
            model_params['feat_sz_in'],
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
            'num_glue': args.fusion_glue_sz,
            'feat_sz_in': args.feat_sz_in       # THIS IS NOT DYNAMICALLY SET!!!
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
            'restriction': args.restriction,
            'blend_sets': args.blend_sets
            }

    split_info = {}
    with open(args.db_params_path, 'rb') as fload:
        split_info = pickle.load(fload)
        if args.new_csv_root is not None:
            split_info['new_csv_root'] = args.new_csv_root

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
    parser.add_argument('feat_sz_in', type=int, help='dimension of OpenPose features')

    parser.add_argument('--wingap', '-w', type=int, help='the difference between window starts [default: same as winlen]')
    parser.add_argument('--feature_extract', '-e', action='store_false', help='set this switch to fine-tune all layers')
    parser.add_argument('--use_default_init', '-u', action='store_true', help='set to use default weight inits instead of the pretrained model')
    parser.add_argument('--blend_sets', '-s', action='store_true', help='set to use dataset blending instead of default leave-one-out splits')
    parser.add_argument('--no_sampler_balancing', '-n', action='store_true', help='disable weighted sampling')
    parser.add_argument('--output_path', '-o', help='optional destination directory path for the model and accuracy log')
    parser.add_argument('--split_idx', '-x', type=int, default=0, help='set the split index to train/test on [default: 0]')
    parser.add_argument('--batch_size', '-b', type=int, default=128, help='set the batch size [default: 128]')
    parser.add_argument('--learning_rate', '-l', type=float, default=1e-3, help='initial learning rate [default: 0.001]')
    parser.add_argument('--momentum', '-m', type=float, default=0.9, help='the momentum parameter for SGD [default: 0.9]')
    parser.add_argument('--restriction', '-r', type=float, default=0.0, help='ratio of frames to trim from clips\' start and finish [default: 0.0]')
    parser.add_argument('--new_csv_root', '-c', help='add if the directory where the .csv feature files is different than the one in the pickle parameters')

    parser.set_defaults(feature_extract=True, use_default_init=False, no_sampler_balancing=False, blend_sets=False)

    args = parser.parse_args()

    main(args)
