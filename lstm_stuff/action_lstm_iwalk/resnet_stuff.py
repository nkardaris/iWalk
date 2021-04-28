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
import skimage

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
    
    def __init__(self, param_dict, mode, transform=None):
        """
        Initialize the dataset entry. Should be able to
        load all necessary aspects of one video clip
        with a specified action class associated with it.
        
        Param dictionary should contain at least:
            - 'data_root': base path to data
            - 'annots': annotations list
            - 'file_fmt': formatting string for data
            - 'first_idx': where to start formatting
            - 'last_idx': where to stop formatting
            - 'clip_info': subdict with clip information
        """
        self.params = param_dict
        self.transform = transform
        self.mode = mode
        self.clip_lens = [len(x) for x in range(param_dict[self.mode]['clips'])]

        self.cs = np.cumsum(self.clip_lens)
        self.total = self.cs[-1]


    def __len__(self):
        #return self.param_dict.last_idx - self.param_dict.first_idx + 1
        return self.total

    def idx2coords(self, elems):
        """
        Get a list of integers elems, each of which corresponds to a global frame
        number. Then look through the clips to find which clip this belongs to
        and what specific local index and return the tuple.
        """

        # sanity check
        if any(elems >= len(self)):
            print("Attempting to access OOB element from a dataset with {} entries!" \
                    .format(len(self)))
            raise ValueError
        
        # setup the search structure and find the clip number
        bins = np.searchsorted(self.cs, elems)

        # find exact coordinates
        res = []
        for e, b in zip(elems, bins):
            if b == 0:  # if first clip, local = global
                r1 = e
            else:   # else get the local index wrt to previous bin
                r1 = e - self.cs[b-1]
            r2 = r1 + self.params['clip_info'][b]['start_idx']  # convert to absolute local frame number
            res.append((b, r2)) # (clip_num, local idx)

        return res


    def __getitem__(self, idx):
        """
        All inputs in idx are GLOBAL indices, must be converted
        before use!
        """
        if torch.is_tensor(idx):
            idcs = idx.tolist()
        elif isinstance(idx, int):
            idcs = [idx]

        idcs = self.idx2coords(idcs)

        samples = []
        for idx in idcs:
            fname = self.params['file_fmt'].format(*idx)    # unpack the tuple into args!
            fpath = os.path.join(self.params['root_dir'], \
                    self.params['clip_info']['split_path'], \
                    fname)
            img = skimage.io.imread(fpath)
            sample = {'frame': img, 'label': self.params['clip_info']['labels'][idx[0]]}

            if self.transform:
                sample = self.transform(sample)

            samples.append(sample)

        return samples


def training_manager(model, train_params, split_info, input_size, shuffle_protocol=None):
    """
    Function that takes as input a clip information and a model
    architecture instance to train & evaluate and then executes it all.
    """

    # Set up data loading
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    ds_dict = {'train': ActionDataset(split_info, data_transforms['train']), \
            'test': ActionDataset(split_info, data_transforms['test'])}
    dl_dict= {x: torch.utils.data.DataLoader(ds_dict[x], batch_size=batch_size, shuffle=True, num_workers=4) for x in ['train', 'test']}

    for epoch in tqdm.tqdm(range(train_params['num_epochs'])):

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for frames, labels in dl_dict[phase]:
                frames = frames.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=='train'):
                    outputs = model(frames)
                    loss = criterion(outputs, labels)

                    # This might change for average pooling in the output!
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds==labels.data)

            epoch_loss = running_loss/len(dl_dict[phase].dataset)
            epoch_acc = running_corrects.double()/len(dl_dict[phase].dataset)

            print('--- STATS ---')
            print('[{} @ epoch {}] Loss: {:.4f} / Acc: {.4f}' \
                    .format(phase, epoch, epoch_loss, epoch_acc))


def hw_model_setup(model_params, device_id, verbose=False):
    """
    Sets up the model and gets it to work with the available hardware
    """

    # Detect if we have a GPU available
    device = torch.device("cuda:{}".format(device_id) if torch.cuda.is_available() else "cpu")

    # Initialize the fine-tuning model for this run
    model_ft, input_size = initialize_model( \
            model_params["model_name"], \
            model_params["num_classes"], \
            model_params["feature_extract"], \
            use_pretrained=True)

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

    # Setup the loss function
    criterion = nn.CrossEntropyLoss()

    return device, model_ft, input_size, optimizer_ft, criterion


def nuke_main():

    """
    Setting up parameters
    """
    # TODO make this compatible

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



    # Set everything up
    device, model_ft, input_size, optimizer_ft, criterion = hw_model_setup()
    
    # Do the work   TODO: make this compatible
    #training_manager(model, train_params, split_info, input_size, shuffle_protocol=None):
    training_manager()
    # Train and evaluate
    #model_ft, hist = train_model(model_ft, dataloaders_dict, criterion, optimizer_ft, num_epochs=num_epochs, is_inception=(model_name=="inception"))

    # Output stuff here # TODO add some kind of persistent exporting
    with open(statfile, 'wb') as fdump:
        pickle.dump({ \
            'model_ft': model_ft, \
            'hist': hist}, \
        fdump)



### Driver code

if __name__=='__main__':
    #train_main()
    #infer_main()

    nuke_main()









