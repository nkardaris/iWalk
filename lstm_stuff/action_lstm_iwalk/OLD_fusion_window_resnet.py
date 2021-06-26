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


    def get_batch_buffer_bootstrap(self, coords, buffer_sz):
        """
        Get buffer initializations for an entire batch of data
        """
        buffer_stack = []
        for clip, frame_after in coords:
            buffer_stack.append(self.get_buffer_bootstrap(clip, frame_after, buffer_sz))
        return torch.stack(buffer_stack, dim=0)

    def get_buffer_bootstrap(self, clip, frame_after, buffer_sz):
        """
        Get a buffer initialization for a single window of data
        """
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

    # TODO: Buffer needs to be batch-dimensional Tensor!!!

    def __init__(self, model_core, buffer_sz, num_classes):
        """
        Given a core model to, run it on sequential frames, storing a buffer of results
        for efficiency, and glue the results together via an FC output layer.
        """
        super(FusionModel, self).__init__()

        self.core = model_core
        #self.core.eval()
        self.glue = nn.Linear(self.core.fc.out_features*buffer_sz, num_classes)
        self.buffer = []
        self.buffer_sz = buffer_sz
        self.numclasses = num_classes
        self.lsm = nn.LogSoftmax(dim=0)


    def bootstrap_buffer(self, window_batch):
        """
        Initialize buffer from raw data.
        Input volume is of the form:
            batch_sz * buffer_sz * <...img_dims>
        Buffer size will be:
            batch_sz * buffer_sz * encoding_dim
        """
        # treat window batches as an image megabatch
        batch_dim = window_batch.shape[0] * window_batch.shape[1]
        img_batch = window_batch.view((batch_dim, *(window_batch.shape[2:])))

        # untangle to get batch-buffer representation
        encodings = self.core(img_batch)
        print('Encodings: {}'.format(encodings.shape))
        self.buffer = encodings.view((window_batch.shape[0], window_batch.shape[1], -1))


    def update_buffer(self, x):
        """
        Update internal buffer with new data.
        Input volume is:
            batch_sz * encoding_dim
        """
        # pick out all buffer elements except the oldest in the buffer
        indices = torch.tensor(list(range(1, self.buffer_sz))).to(next(self.parameters()).device)
        new_buffer = torch.index_select(self.buffer, 1, indices)
        
        # then simply concatenate the new buffer with the new batch of encodings
        self.buffer.detach()
        self.buffer = torch.cat((new_buffer, x.unsqueeze(dim=1)), dim=1)


    def _apply(self, fn):
        """
        Override .to() etc. methods to work on the buffer as well.
        """
        super(FusionModel, self)._apply(fn)
        if isinstance(self.buffer, torch.Tensor):
            self.buffer = fn(self.buffer)
        return self 


    def forward(self, data_in):
        """
        This is tricky:
            data_in is a window batch
            we need to access the buffer slice for our batches
            we do this by reshaping the buffer as:
                batch_size * [flattened everything else]
            this way the glue layer goes through ok
        """
        #print('Forward data IN: {}\n{}'.format(data_in.shape, data_in))
        x = self.core(data_in)
        #print('Buffer update data: {}\n{}'.format(x.shape, x))
        #print('PRE-UPDATE: Buffer state: {}\n{}'.format(self.buffer.shape, self.buffer))
        self.update_buffer(x)
        #print('POST-UPDATE: Buffer state: {}\n{}'.format(self.buffer.shape, self.buffer))
        #raise Exception
        buff = self.buffer.view((self.buffer.shape[0], -1))
        x = self.glue(buff)
        x = self.lsm(x)
        return x


# Functions

def set_parameter_requires_grad(model, feature_extracting):
    """
    Disables gradients for frozen layers
    """
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


def deactivate_batchnorm(m):
    if isinstance(m, nn.BatchNorm2d):
        m.reset_parameters()
        m.eval()
        with torch.no_grad():
            m.weight.fill_(1.0)
            m.bias.zero_()


def setup_fusion_model(num_glue, buffer_sz, num_classes, feature_extract, use_pretrained=True):
    """
    Set up the fusion model, with a ResNet18 core modified to give a feature vector output,
    concatenated over a frame window to feed into the fusion layers of a fusion model.
    """
    model_core = models.resnet18(pretrained=use_pretrained)
    set_parameter_requires_grad(model_core, feature_extract)
    model_core.eval()
    model_core.apply(deactivate_batchnorm)
    num_ftrs = model_core.fc.in_features
    model_core.fc = nn.Linear(num_ftrs, num_glue)
    input_size = 224

    model_fus = FusionModel(model_core, buffer_sz, num_classes)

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

def debug_zone(ds_dict, split_info, device, model, optimizer):

    reporter = MemReporter()

    print('Training dataset')
    print(len(ds_dict['train']))
    
    doi = ds_dict['train']

    bootstrap_batch = doi.get_batch_buffer_bootstrap([(1,10), (10, 15)], model.buffer_sz)
    model.bootstrap_buffer(bootstrap_batch.to(device))

    print('Bootstrap batch: {}'.format(bootstrap_batch.shape))
    print('Buffer state: {}\n{}'.format(model.buffer.shape, model.buffer))

    for s in doi:
        print('An example of dataset frames bundle')
        print(s['frames'][0].shape)
        break


    dbg_dl = torch.utils.data.DataLoader(doi, batch_size=2, shuffle=True, num_workers=4) 
 
    batch = []
    for b in dbg_dl:
        batch = b
        break

        # batch['frames'] is a list
        # length: winlen, elements: batch * [image_dims]

    #model.eval()
    #with torch.no_grad():       # CUDA OOM without this... why?
    lim = 100
    #model.core.eval()
    #model.eval()
    try:
        for i in tqdm.tqdm(range(lim)):
            print('Frame batchlets in window: {}'.format(len(batch['frames'])))
            print('Batchlet shape: {}'.format(batch['frames'][0].shape))
            for x, f in enumerate(batch['frames']):
                #print('Frame data:\n{}'.format(f))
                optimizer.zero_grad()
                
                #for param in model.parameters():
                #    param.grad = None
                #for param in model.core.parameters():
                #    param.grad=None
                #model.buffer.grad = None
                #model.core.fc.grad = None
                outputs = model(f.to(device))
                #print('Buffer gradient shape: {}'.format(model.buffer.grad.shape))
                #print('Core model FC gradient shape: {}'.format(model.core.fc.weight.grad.shape))
                #print('Output gradient shape: {}'.format(outputs.grad.shape))
                f.cpu().detach()

            #print('Model outputs: {}'.format(outputs.shape))
            #print('Buffer size: {}'.format(model.buffer.shape))
            #outputs.cpu().detach()
    except:
        reporter.report()
        traceback.print_exc()
        #print('Buffer gradient shape: {}'.format(model.buffer.grad.shape))
        #print('Core model FC gradient shape: {}'.format(model.core.fc.weight.grad.shape))
        #print('Output gradient shape: {}'.format(outputs.grad.shape))
    finally:
        print('Buffer state: {}\n{}'.format(model.buffer.shape, model.buffer))

    raise Exception


def get_weighted_sampler(split_info, dataset, replacement=True):
    """
    Returns a sampler object for balanced sampling in a given dataset
    """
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

    debug_zone(ds_dict, split_info, device, model, optimizer)
    if train_params['use_sampler']:
        # TODO: should there be two samplers or one?
        print('Fix the sampler logic for windows!!!')
        raise NotImplementedError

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
                clip, frame = batch['dbg']

                # bootstrap the model's buffer
                coords = list(zip(clip, frame))
                bootstrap_batch = ds_dict[phase] \
                        .get_batch_buffer_bootstrap(coords, model.buffer_sz)
                model.bootstrap_buffer(bootstrap_batch.to(device))

                # now loop for all frames in the sample
                for frame in frames:
                    optimizer.zero_grad()   # hopefully this fixes the CUDA OOM error

                    with torch.set_grad_enabled(phase=='train'):
                        outputs = model(frame.to(device))   # internally updates buffer

                        # This might change for average pooling in the output!
                        #_, preds = torch.max(outputs, 1)
                        print("Outputs: {}, labels: {}".format(outputs.shape, labels.shape))
                        loss = criterion(outputs.cpu(), labels)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                        running_loss += loss.item()
                        _, preds = torch.max(outputs.cpu(), 1)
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
            'buffer_sz': args.fusion_buffer_sz,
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
    parser.add_argument('fusion_buffer_sz', type=int, help='buffer depth in the fusion model')
    parser.add_argument('fusion_glue_sz', type=int, help='resnet output size in the fusion model')

    parser.add_argument('--wingap', '-w', type=int, help='the difference between window starts [default: same as winlen]')
    parser.add_argument('--feature_extract', '-e', action='store_true', help='set this switch to fine-tune all layers')
    parser.add_argument('--use_default_init', '-u', action='store_true', help='set to use default weight inits instead of the pretrained model')
    parser.add_argument('--no_sampler_balancing', '-n', action='store_true', help='disable weighted sampling')
    parser.add_argument('--output_path', '-o', help='optional destination directory path for the model and accuracy log')
    parser.add_argument('--split_idx', '-x', type=int, default=0, help='set the split index to train/test on [default: 0]')
    parser.add_argument('--batch_size', '-b', type=int, default=128, help='set the batch size [default: 128]')
    parser.add_argument('--learning_rate', '-l', type=float, default=1e-3, help='initial learning rate [default: 0.001]')
    parser.add_argument('--momentum', '-m', type=float, default=0.9, help='the momentum parameter for SGD [default: 0.9]')

    parser.set_defaults(feature_extract=False, use_default_init=False, no_sampler_balancing=False)

    args = parser.parse_args()

    main(args)
