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
from collections import OrderedDict

# local import
import tools


print("--- VERIFYING INSTALLATION ---")
print("PyTorch Version: ",torch.__version__)
print("Torchvision Version: ",torchvision.__version__)
print("Number of GPUs available: {}".format(torch.cuda.device_count()))
print("--- VERIFICATION DONE ---")


"""
Helper Functions
"""
def train_model(model, dataloaders, criterion, optimizer, num_epochs=25, is_inception=False):
    since = time.time()

    val_acc_history = []

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in tqdm.tqdm(range(num_epochs)):
        #print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        #print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    # Get model outputs and calculate loss
                    # Special case for inception because in training it has an auxiliary output. In train
                    #   mode we calculate the loss by summing the final output and the auxiliary output
                    #   but in testing we only consider the final output.
                    if is_inception and phase == 'train':
                        # From https://discuss.pytorch.org/t/how-to-optimize-inception-model-with-auxiliary-classifiers/7958
                        outputs, aux_outputs = model(inputs)
                        loss1 = criterion(outputs, labels)
                        loss2 = criterion(aux_outputs, labels)
                        loss = loss1 + 0.4*loss2
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

            # deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
            if phase == 'val':
                val_acc_history.append(epoch_acc)

        print()

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best val Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)
    return model, val_acc_history


def set_parameter_requires_grad(model, feature_extracting):
    """
    Disables gradients for frozen layers
    """
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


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
        model_ft.fc = nn.Linear(num_ftrs, num_classes)  #nn.Sequential(
                #nn.Linear(num_ftrs, num_classes),
                #nn.ReLU())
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



def train_main():

    """
    Setting up parameters
    """

    # Choose the dumpfile
    statfile = 'statfile.pkl'

    # Choose which GPU to run on
    device_id = 3

    # Top level data directory. Here we assume the format of the directory conforms
    #   to the ImageFolder structure
    data_dir = "../data/hymenoptera_data"

    # Models to choose from [resnet, alexnet, vgg, squeezenet, densenet, inception]
    model_name = "resnet"

    # Number of classes in the dataset
    num_classes = 2

    # Batch size for training (change depending on how much memory you have)
    batch_size = 8

    # Number of epochs to train for
    num_epochs = 15

    # Flag for feature extracting. When False, we finetune the whole model,
    #   when True we only update the reshaped layer params
    feature_extract = True

    # Initialize the model for this run
    model_ft, input_size = initialize_model(model_name, num_classes, feature_extract, use_pretrained=True)

    # Print the model we just instantiated
    print(model_ft)


    """
    Load and preprocess data
    """

    # Data augmentation and normalization for training
    # Just normalization for validation
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    print("Initializing Datasets and Dataloaders...")

    # Create training and validation datasets
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'val']}
    # Create training and validation dataloaders
    dataloaders_dict = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=4) for x in ['train', 'val']}

    # Detect if we have a GPU available
    device = torch.device("cuda:{}".format(device_id) if torch.cuda.is_available() else "cpu")


    """
    Set up the model and optimizer
    """

    # Send the model to GPU
    model_ft = model_ft.to(device)

    # Gather the parameters to be optimized/updated in this run. If we are
    #  finetuning we will be updating all parameters. However, if we are
    #  doing feature extract method, we will only update the parameters
    #  that we have just initialized, i.e. the parameters with requires_grad
    #  is True.
    params_to_update = model_ft.parameters()
    print("Params to learn:")
    if feature_extract:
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
    optimizer_ft = optim.SGD(params_to_update, lr=0.001, momentum=0.9)


    """
    Set up the criterion and execute the evaluation
    """
    # Setup the loss fxn
    criterion = nn.CrossEntropyLoss()

    # Train and evaluate
    model_ft, hist = train_model(model_ft, dataloaders_dict, criterion, optimizer_ft, num_epochs=num_epochs, is_inception=(model_name=="inception"))

    with open(statfile, 'wb') as fdump:
        pickle.dump({ \
            'model_ft': model_ft, \
            'hist': hist}, \
        fdump)

##################################################################################

def model_inference(model, video_cap, input_size, num_frame_skip=0, num_frames_proc=None):
    """
    Use the forward pass of the given model on an OpenCV video capture object,
    processing a total number of num_frames_proc (None = all until video runs out),
    and optionally also skipping frames if necessary.

    Returns statistics for processing time.
    """

    # A helpful function to check frame limits
    def frame_lim_flag(cnt, lim):
        if not lim:
            return True
        else:
            return cnt < lim

    # TODO implement this if it becomes necessary
    if num_frame_skip > 0:
        raise NotImplementedError
    
    # Set the model to evaluation mode
    model.eval()

    # Read the first frame
    ret, frame = video_cap.read()
    infer_times = []

    # Loop over the video frames
    while frame_lim_flag(len(infer_times), num_frames_proc):
	
        # apparently necessary for torchvision models
        tfs = transforms.Compose([ \
                transforms.ToPILImage(), \
                transforms.Resize(input_size), \
                transforms.ToTensor(), \
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

        # WARNING: tensor shape is BATCH_SZ * CHANNELS * HEIGHT * WIDTH,
        # so here we need BATCH_SZ = 1 and therefore a leading 4th dimension
        data_in = tfs(frame).unsqueeze(0)

        #print("--- DEBUG INPUT DATA ---")
        #print(type(data_in))
        #print(data_in.shape)
        #print("------------------------")

        # time model inference
        t1 = time.time()
        output = model(data_in)
        infer_times.append(time.time() - t1)
        
        # get next frame; in we're done, break the loop
        ret, frame = video_cap.read()
        if not ret:
            break

    print("Video inference complete, went through {} frames in {} seconds." \
            .format(len(infer_times), np.sum(infer_times)))
    print("AVG / STD: {} / {}".format(np.mean(infer_times), np.std(infer_times)))
    
    return np.array(infer_times)

def read_video(video_file):
    """
    Read a video file from disk, returning cv2 video capture object.
    WARNING: the capture needs to be .release()'d in every possible
    code execution path.
    """
    cap = cv2.VideoCapture(video_file)

    if not cap.isOpened():
        print('Error opening video stream: {}' \
                .format(video_file))
        cap.release()
        raise IOError

    print('Opened video capture, total frames: {}' \
            .format(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    return cap



def infer_main():
    # Choose the dumpfile
    statfile = 'statfile_infer.pkl'

    # Choose which GPU to run on
    device_id = 3

    # Top level data directory. Here we assume the format of the directory conforms
    #   to the ImageFolder structure
    data_dir = "../../flow_iwalk/"
    test_video = "test_video.mp4"

    # Models to choose from [resnet, alexnet, vgg, squeezenet, densenet, inception]
    model_name = "resnet"

    # Number of classes in the dataset
    num_classes = 2

    # Batch size for training (change depending on how much memory you have)
    batch_size = 8

    # Number of epochs to train for
    num_epochs = 15

    # Flag for feature extracting. When False, we finetune the whole model,
    #   when True we only update the reshaped layer params
    feature_extract = True

    # Initialize the model for this run
    model_ft, input_size = initialize_model(model_name, num_classes, feature_extract, use_pretrained=True)

    # Print the model we just instantiated
    print(model_ft)

    # define how many inference sample frames from the videocap we'll use
    num_frames = 1e2

    cap = read_video(os.path.join(data_dir, test_video))

    try:
        stats = model_inference(model_ft, cap, input_size, num_frames_proc=num_frames)
    finally:
        cap.release()
    

#######################################################

# Classes

class ActionDataset(torch.utils.data.Dataset):
    """
    Class to wrap the functionalities of a dataset
    from the iWalk project.
    """
    
    def __init__(self, split_idx, param_dict, mode, transform=None):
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
        self.clip_ids = self.params['splits'][split_idx][mode+'ing']
        self.clip_lens = []
        for i in self.clip_ids:
            clip = self.params['clips'][i]
            clip_len = int(clip['endFrame'] - clip['startFrame'] + 1)
            self.clip_lens.append(clip_len)

        self.clip_lens[0] -= 1  # IMPORTANT DETAIL: indexing starts at 0!
        self.cs = np.cumsum(self.clip_lens)
        self.total = self.cs[-1] + 1 # side effect of above indexing fix
        self.clip_lens[0] += 1 # restore length semantics

    def __len__(self):
        return self.total

    #def idcs2coords(self, elems):
    #    """
    #    Get a list of integers elems, each of which corresponds to a global frame
    #    number. Then look through the clips to find which clip this belongs to
    #    and what specific local index and return the tuple.
    #    """
    #    # sanity check
    #    if any(elems) >= len(self):
    #        print("Attempting to access OOB element from a dataset with {} entries!" \
    #                .format(len(self)))
    #        raise ValueError
    #    
    #    # setup the search structure and find the clip number
    #    bins = np.searchsorted(self.cs, elems)

    #    # find exact coordinates
    #    res = []
    #    for e, b in zip(elems, bins):
    #        if b == 0:  # if first clip, local = global
    #            r1 = e
    #        else:   # else get the local index wrt to previous bin
    #            r1 = e - self.cs[b-1]
    #        r2 = r1 + self.params['clips'][b]['startFrame']  # convert to absolute local frame number
    #        res.append((b, int(r2))) # (clip_num, local idx)

    #    return res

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
        r2 = r1 + self.params['clips'][clid]['startFrame']  # convert to absolute local frame number
        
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


#    def get_clip_frames(self, clip):
#        """
#        Get indices for frames of a certain clip
#        """
#        if clip > len(self.clip_lens):
#            print("Attempting to get frame indices for OOB clip {} out of {}!" \
#                    .format(clip, len(self.clip_lens)))
#            raise ValueError
#
#        clid = self.clip_ids[clip]
#        base = 0 if clip==0 else self.cs[clid-1]
#        low = int(self.params['clips'][clid]['startFrame']) + base
#        high = int(self.params['clips'][clid]['endFrame']) + low
#        return list(range(low, high))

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
            raise Exception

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

        img = self.load_img(clip, frame)

        if self.transform:
            img = self.transform(img)

        sample = {'frame': img, 'label': self.params['clips'][clip]['class_label'], 'dbg': (clip, frame)}

        return sample


def debug_zone(ds_dict, split_info, device):


    for i in range(len(ds_dict['train'])):
        sample = ds_dict['train'][i]['label']
        if not isinstance(sample, int):
            print("Not an integer at {}, found: {}".format(i, sample))
            raise Exception
        if sample == 5:
            print("Found a 5 in {}".format(i))
            raise Exception

    print("AOK actually...")
    raise Exception

    print("--- Training dataset normalization information ---")
    ds_sum = torch.zeros((3,1))
    for i in range(10):
        print("Max/min/avg:\n{} - {} - {}".format( \
                torch.max(ds_dict['train'][i]['frame']), \
                torch.min(ds_dict['train'][i]['frame']), \
                torch.mean(ds_dict['train'][i]['frame'])))
    
    raise Exception

    for i in range(len(ds_dict['train'])):
        # ToTensor goes from PIL image to C*H*W tensor
        # summation should occur channel-wise, so reduce dims 1,2 only
        #ds_sum += torch.sum(torchvision.transforms.ToTensor()(ds_dict['train'][i]['frame']), dim=(1,2))
        ds_sum += torch.sum(ds_dict['train'][i]['frame'], dim=(1,2)).unsqueeze(1) / 224 / 224

    channel_mean = ds_sum / len(ds_dict['train'])
    ds2_sum = torch.zeros((3,1))
    for i in range(len(ds_dict['train'])):
        # ToTensor goes from PIL image to C*H*W tensor
        # summation should occur channel-wise, so reduce dims 1,2 only
        #ds2_sum += torch.pow(torch.sum(torchvision.transforms.ToTensor()(ds_dict['train'][i]['frame']), dim=(1,2)) - channel_mean, 2)
        ds2_sum += torch.pow( \
                (torch.sum(ds_dict['train'][i]['frame'], dim=(1,2)).unsqueeze(1) - channel_mean)/224/224, 2)

    channel_std = torch.pow(ds2_sum / (len(ds_dict['train'])-1), 0.5)

    print("Computation concluded:\nMEAN / STDDEV\n{} / {}\n------------".format(channel_mean, channel_std))
    raise Exception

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
        if s in ss:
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
            #transforms.RandomResizedCrop(input_size),  # original
            #transforms.RandomAffine(degrees=10, translate=(0.25, 0.25), scale=(0.5, 1.5)),  # OPT 1: affine warp...
            #transforms.CenterCrop(int(input_size*1.5)),  # ... and simple center crop
            transforms.Resize(input_size),  # OPT 2: just resize
            transforms.RandomHorizontalFlip(),
            #transforms.RandomVerticalFlip(),
            #transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.25),
            transforms.RandomGrayscale(p=0.25),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.ToPILImage(),
            #transforms.Resize(input_size),
            #transforms.CenterCrop(int(input_size*1.5)),
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    ds_dict = {mode: ActionDataset(train_params['split_idx'], split_info, mode, data_transforms[mode]) \
            for mode in ['train', 'test']}
    
    print("Dataset distributions (train, test):\n{}\n{}" \
            .format(ds_dict['train'].get_class_dist(), \
            ds_dict['test'].get_class_dist()))

    #debug_zone(ds_dict, split_info, device)
    dl_samplers = {mode: get_weighted_sampler(split_info, ds_dict[mode]) for mode in ['train', 'test']}
    # TODO: should there be two samplers or one?

    dl_dict = {x: torch.utils.data.DataLoader(ds_dict[x], \
            batch_size=train_params['batch_size'], \
            shuffle=True, num_workers=4) \
            #sampler=dl_samplers[x], num_workers=4) \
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
            'num_epochs': args.num_epochs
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

    parser.add_argument('--feature_extract', '-e', action='store_true', help='set this switch to fine-tune all layers')
    parser.add_argument('--use_default_init', '-u', action='store_true', help='set to use default weight initialization instead of pretrained model')
    parser.add_argument('--output_path', '-o', help='optional destination directory path for the model and accuracy log')
    parser.add_argument('--split_idx', '-x', type=int, default=0, help='set the split index to train/test on [default: 0]')
    parser.add_argument('--batch_size', '-b', type=int, default=128, help='set the batch size [default: 128]')
    parser.add_argument('--learning_rate', '-l', type=float, default=1e-3, help='initial learning rate [default: 0.001]')
    parser.add_argument('--momentum', '-m', type=float, default=0.9, help='the momentum parameter for SGD [default: 0.9]')

    parser.set_defaults(feature_extract=False, use_default_init=False)

    args = parser.parse_args()

    main(args)









