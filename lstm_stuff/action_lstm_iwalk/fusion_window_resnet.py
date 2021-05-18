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

# local import
import tools

print("--- VERIFYING INSTALLATION ---")
print("PyTorch Version: ",torch.__version__)
print("Torchvision Version: ",torchvision.__version__)
print("Number of GPUs available: {}".format(torch.cuda.device_count()))
print("--- VERIFICATION DONE ---")


# Classes

class WindowDataset(torch.utils.data.Dataset):
    """
    Class to wrap the functionalities of a dataset
    from the iWalk project in rolling windows.
    """
    
    def __init__(self, split_idx, param_dict, mode, winlen, wingap=None, transform=None):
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

        self.params = param_dict
        self.transform = transform
        self.mode = mode
        self.winlen = winlen
        self.wingap = self.winlen
        if wingap is not None:
            self.wingap = wingap
        self.clip_ids = self.params['splits'][split_idx][mode+'ing']
        self.clip_lens = []
        for n, i in enumerate(self.clip_ids):
            clip = self.params['clips'][i]
            clip_len = int(clip['endFrame'] - clip['startFrame'] + 1 - (self.winlen - self.wingap)) // self.wingap
            if clip_len == 0:
                del self.clip_ids[n]
                continue
            self.clip_lens.append(clip_len)

        self.clip_lens[0] -= 1  # IMPORTANT DETAIL: indexing starts at 0!
        self.cs = np.cumsum(self.clip_lens)
        self.total = self.cs[-1] + 1 # side effect of above indexing fix
        self.clip_lens[0] += 1 # restore length semantics


    def __len__(self):
        return self.total


    def idx2coords(self, elem):
        # sanity check
        if elem >= len(self):
            print("Attempting to access OOB element from a dataset with {} entries!" \
                    .format(len(self)))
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


    def get_buffer_bootstrap(self, clip, frame_after, buffer_sz):
        imgs = []
        frame_ids = list(range(frame_after-buffer_sz, frame_after))
        for f in frame_ids:
            try:
                img = self.load_img(clip, f)
                if self.transform:
                    img = self.transform(img)
                imgs.append(img)
            except FileNotFoundError:
                continue
        return torch.stack(imgs, dim=0)


    def get_clip(self, idx):
        clid = self.clip_ids[idx]
        return self.params['clips'][clid]


    def get_clip_frame(self, clip, frame):
        clid = self.clip_ids[clip]
        img = self.load_img(clid, frame)
        if self.transform:
            img = self.transform(img)
        sample = {'frame': img, 'label': self.params['clips'][clid]['class_label'], 'dbg': (clid, frame)}
        return sample


    def __getitem__(self, idx):
        """
        All inputs in idx are GLOBAL indices, must be converted
        before use!
        """
        #if torch.is_tensor(idx):
        #    idcs = idx.tolist()
        #elif isinstance(idx, int):
        #    idcs = [idx]

        #idcs = self.idx2coords(idcs)

        clip, frame = self.idx2coords(idx)

        imgs = []
        for i in range(frame, frame+self.winlen):
            img = self.load_img(clip, frame)
            if self.transform:
                img = self.transform(img)
            imgs.append(img)

        sample = {'frames': imgs, 'label': self.params['clips'][clip]['class_label'], 'dbg': (clip, frame)}
        return sample


class FusionModel(torch.nn.Module):
    """
    Model that concatenates and then fuses feature vectors over a rolling window.
    """

    def __init__(self, model_core, window_length, num_classes):
        """
        Given a core model to, run it on sequential frames, storing a buffer of results
        for efficiency, and glue the results together via an FC output layer.
        """
        super(FusionModel, self).__init__()

        self.core = copy.deepcopy(model_core)
        self.glue = nn.Linear(self.core.fc.out_features*window_length, num_classes)
        self.buffer = []
        self.winlen = window_length
        self.numclasses = num_classes

    def get_buffer_tensor(self):
        """
        Convert internal buffer to a tensor
        """
        if len(self.buffer) != self.winlen:
            print('WARNING: requested buffer at capacity {} / {}' \
                    .format(len(self.buffer), self.winlen))
        return torch.cat(self.buffer)

    def bootstrap_buffer(img_batch):
        """
        Initialize buffer from raw data.
        """
        self.buffer = []
        encodings = self.core(img_batch)
        for i in encodings.shape[0]:
            self.buffer.append(encodings[i,...].squeeze())

    def update_buffer(self, x):
        """
        Update internal buffer. If at capacity, remove element at [0]
        befor appending the new element, returning True.
        If not, just append and return False.
        """
        if len(self.buffer) < self.winlen:
            self.buffer.append(x.squeeze())
            return False

        del self.buffer[0]
        self.buffer.append(x.squueze())
        return True

    def forward(self, data_in):
        x = self.core(data_in)
        flag = self.update_buffer(x)
        if flag:
            x = self.get_buffer_tensor()
            x = self.glue(x)
            return x
        else:
            return None

# Functions

def set_parameter_requires_grad(model, feature_extracting):
    """
    Disables gradients for frozen layers
    """
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


def setup_fusion_model(num_glue, winlen, num_classes, feature_extract, use_pretrained=True):
    """
    Set up the fusion model, with a ResNet18 core modified to give a feature vector output,
    concatenated over a frame window to feed into the fusion layers of a fusion model.
    """
    model_core = models.resnet18(pretrained=use_pretrained)
    set_parameter_requires_grad(model_core, feature_extract)
    num_ftrs = model_ft.fc.in_features
    model_core.fc = nn.Linear(num_ftrs, num_glue)
    input_size = 224

    model_fus = FusionModel(model_core.state_dict(), winlen, num_classes)

    return model_fus, input_size


def initialize_model(model_name, num_classes, feature_extract, use_pretrained=True):
    # Initialize these variables which will be set in this if statement. Each of these
    #   variables is model specific.
    model_ft = None
    input_size = 0

    if model_name == "resnet":
        """ Resnet18
        """
        model_ft = models.resnet18(pretrained=use_pretrained)
        #model_ft = models.resnet50(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "alexnet":
        """ Alexnet
        """
        model_ft = models.alexnet(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier[6].in_features
        model_ft.classifier[6] = nn.Linear(num_ftrs,num_classes)
        input_size = 224

    elif model_name == "vgg":
        """ VGG11_bn
        """
        model_ft = models.vgg11_bn(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier[6].in_features
        model_ft.classifier[6] = nn.Linear(num_ftrs,num_classes)
        input_size = 224

    elif model_name == "squeezenet":
        """ Squeezenet
        """
        model_ft = models.squeezenet1_0(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1,1), stride=(1,1))
        model_ft.num_classes = num_classes
        input_size = 224

    elif model_name == "densenet":
        """ Densenet
        """
        model_ft = models.densenet121(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier.in_features
        model_ft.classifier = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "inception":
        """ Inception v3
        Be careful, expects (299,299) sized images and has auxiliary output
        """
        model_ft = models.inception_v3(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        # Handle the auxilary net
        num_ftrs = model_ft.AuxLogits.fc.in_features
        model_ft.AuxLogits.fc = nn.Linear(num_ftrs, num_classes)
        # Handle the primary net
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs,num_classes)
        input_size = 299

    else:
        print("Invalid model name, exiting...")
        exit()

    return model_ft, input_size

def debug_zone(ds_dict, split_info, device):
    print('Training dataset')
    print(len(ds_dict['train']))
    for i in range(0, 30000, 1000):
        #print(ds_dict['train'][i]['frame'])
        print(ds_dict['train'][i]['label'])
    print('Train CS: {}'.format(ds_dict['train'].cs))
    with open('train_cs.pkl', 'wb') as fout:
        pickle.dump(ds_dict['train'].cs, fout)

    print('-----')
    print('Test dataset')
    print(len(ds_dict['test']))
    labels = [0, 0, 0, 0, 0, 0]
    #for i in range(len(ds_dict['test'])):
    #    #print(ds_dict['train'][i]['frame'])
    #    tt = ds_dict['test'][i]
    #    if i < 1000 and i > 900:
    #        print(tt['dbg'])
    #    labels[tt['label']] += 1

    #print('Test distribution: {}'.format(labels))
    print('Test CS: {}'.format(ds_dict['test'].cs))

    print('Possible classes: {}'.format(split_info['classes']))

    doi = ds_dict['test']

    num_labels = len(split_info['classes'])
    num_cnts = np.zeros(num_labels)
    for idx in doi.clip_ids:
        c = split_info['clips'][idx]
        num_cnts[c['class_label']] += c['endFrame'] - c['startFrame'] + 1
    
    weights = 1. / num_cnts
    print('SAMPLER Base Weights: {}'.format(weights))

    weights_all = []
    for idx in doi.clip_ids:
        c = split_info['clips'][idx]
        w = weights[c['class_label']]
        for i in range(int(c['startFrame']), int(c['endFrame'])+1):
            weights_all.append(w)

    print('Dataset length: {}, weight length: {}' \
            .format(len(doi), len(weights_all)))

    dl_sampler = torch.utils.data.WeightedRandomSampler(weights_all, len(weights_all), replacement=False)
    cnt = 0
    while (True):
        ll = list(dl_sampler)
        ss = set(ll)
        if 5 in ss:
            print(cnt)
            #print(ll)
            break
        cnt += 1

    model = torch.load('/home/gasm/Documents/resnet.pt')
    model.to(device)
    dl_dbg = torch.utils.data.DataLoader(doi, batch_size=128, sampler=dl_sampler)
    occ_cnt = np.zeros(len(split_info['classes']))
    for i, s in enumerate(dl_dbg):
        for l in s['label']:
            occ_cnt[l] += 1
        print('OCCs: {}'.format(occ_cnt))
        outputs = model(s['frame'].to(device))
        print(outputs)
        _, preds = torch.max(outputs, 1)
        print(preds)
        print(s['label'])
        xx = tools.conf_matrix( \
                s['label'].cpu().detach().numpy(), \
                preds.cpu().detach().numpy(), \
                len(split_info['classes']))
        print('Confusion matrix:\n{}'.format(xx))
        if i >= 0:
            break

    print('Final OCCs: {}'.format(occ_cnt))

    i = 0
    xx = []
    for i in range(len(doi.clip_lens)):
        if doi.get_clip_class(i) == 5:
            continue
        xx.append(i)

    corrects = 0
    for i in xx:
        preds = []
        labels = []
        clip = doi.get_clip(i)
        for idx in range(int(clip['startFrame']), int(clip['endFrame'])+1):
            s = doi.get_clip_frame(i, idx)
            frame = s['frame']
            label = s['label']

            frame = frame.unsqueeze(dim=0).to(device)
            output = model(frame)
            _, pred = torch.max(output, 1)
            pred.detach().cpu()
            preds.append(pred.tolist()[0])
            labels.append(label)
        
        tabs = np.zeros(len(split_info['classes']))
        for p in preds:
            tabs[p] += 1
        pred_clip = np.argmax(tabs)
        label_clip = labels[0]
        if pred_clip == label_clip:
            corrects += 1

    print('Clip accuracy: {:.3f}'.format(100.0*corrects/len(xx)))

    #print('Expected/Computed:\n{}\n{}' \
    #        .format(labels, preds))

    raise Exception


def get_weighted_sampler(split_info, dataset, replacement=True):
    '''
    Returns a sampler object for balanced sampling in a given dataset
    '''
    num_labels = len(split_info['classes'])
    num_cnts = np.zeros(num_labels)
    for idx in dataset.clip_ids:
        c = split_info['clips'][idx]
        num_cnts[c['class_label']] += c['endFrame']-c['startFrame']+1
    
    weights = 1. / num_cnts
    weights_all = []
    for idx in dataset.clip_ids:
        c = split_info['clips'][idx]
        w = weights[c['class_label']]
        for i in range(int(c['startFrame']), int(c['endFrame'])+1):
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
    ds_dict = {mode: WindowDataset(train_params['split_idx'], split_info, mode, \
            train_params['winlen'], train_params['wingap'], data_transforms[mode]) \
            for mode in ['train', 'test']}

    #debug_zone(ds_dict, split_info, device)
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
                frames = batch['frame'].to(device)
                labels = batch['label'].to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=='train'):
                    outputs = model(frames)
                    loss = criterion(outputs, labels)

                    # This might change for average pooling in the output!
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * frames.size(0)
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
    model_ft, input_size = initialize_model( \
            model_params["name"], \
            model_params["num_classes"], \
            model_params["feature_extract"], \
            use_pretrained=model_params["use_pretrained"])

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
        params_to_update = []
        for name,param in model_ft.named_parameters():
            if param.requires_grad == True:
                params_to_update.append(param)
                print("\t",name)
    else:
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
            'use_pretrained': not args.use_default_init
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
            'use_sampler': not args.no_sampler_balancing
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
    parser.add_argument('winlen', type=int, help='the number of frames per window')

    parser.add_argument('--wingap', '-w', type=int, help='the difference between window starts [default: same as winlen]')
    parser.add_argument('--feature_extract', '-e', action='store_true', help='set this switch to fine-tune all layers')
    parser.add_argument('--use_default_init', '-u', action='store_true', help='set to use default weight initialization instead of pretrained model')
    parser.add_argument('--no_sampler_balancing', '-n', action='store_true', help='disable weighted sampling')
    parser.add_argument('--output_path', '-o', help='optional destination directory path for the model and accuracy log')
    parser.add_argument('--split_idx', '-x', type=int, default=0, help='set the split index to train/test on [default: 0]')
    parser.add_argument('--batch_size', '-b', type=int, default=128, help='set the batch size [default: 128]')
    parser.add_argument('--learning_rate', '-l', type=float, default=1e-3, help='initial learning rate [default: 0.001]')
    parser.add_argument('--momentum', '-m', type=float, default=0.9, help='the momentum parameter for SGD [default: 0.9]')

    parser.set_defaults(feature_extract=False, use_default_init=False, no_sampler_balancing=False)

    args = parser.parse_args()

    main(args)
