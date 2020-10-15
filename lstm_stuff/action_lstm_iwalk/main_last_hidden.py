import argparse
import os
import sys
import shutil
import time
import numpy as np
import scipy.io

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.nn.functional as F

from model_last_hidden import LSTMPredictor
from utils import AverageMeter, accuracy, unsort, calculate_video_results
from dataset import pose_data

def main():

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    parser = argparse.ArgumentParser(description="Read input/output folder for lstm")
    parser.add_argument('--input', '-i', type=str, help='input directory')
    parser.add_argument('--output', '-o', type=str, help='output directory')
    parser.add_argument('--classes', '-c', type=int, help='number of classes')
    # Parse arguments
    args = parser.parse_args()
    input_dir = args.input
    output_dir = args.output
    n_class = args.classes
    #print(input_dir)
    #input_dir_split = input_dir.split('/')
    #input_dir_split[5] = 'body3d_norm_noLow'
    #input_dir_split[6] = 'iwalk_exper_body3d_norm_noLow'
    #model_dir = os.path.join("/",input_dir_split[1],input_dir_split[2],input_dir_split[3],
    #                         input_dir_split[4],input_dir_split[5],input_dir_split[6],input_dir_split[7],
    #                         input_dir_split[8],input_dir_split[9],input_dir_split[10],'checkpoint.pth')
    #print(input_dir_split)
    #pretrain = torch.load(model_dir)
    #print('Model loaded')


    #PARAMETERS
    # Min/max sequence length
    args.max_length = 150
    # Number of units in the hidden (recurrent) layer
    args.n_hidden = 256
    # Number of training sequences in each batch
    args.n_batch = 256
    # Optimization learning rate
    args.learning_rate = 0.1
    args.momentum = 0.9
    # All gradients above this will be clipped
    args.grad_clip = 100
    # How often should decay the lr
    args.epoch_size = 100
    args.lr_decay = 0.10
    # Number of epochs to train the net
    args.start_epoch = 1
    args.num_epochs = 300
    # Weight Decay Regularization
    args.weight_decay = 1e-5
    # Features Dimensions
    args.feat_dim = 84
    # Number of classes
    args.n_class = n_class

    args.arch = 'lstm_3d_19c'
    args.print_freq = 3
    args.workers = 6
    args.use_gpu = torch.cuda.is_available()
    args.use_pretrain = 0

    best_prec1 = 0

    #global args, best_prec1

    mat = scipy.io.loadmat(os.path.join(input_dir, 'dataLSTM.mat'))
    train_data = mat['train_data']
    train_label = np.int32(mat['train_label'])
    train_mask = []#np.int32(mat['train_mask'])
    test_data = mat['test_data']
    test_label = np.int32(mat['test_label'])
    test_mask = []#np.int32(mat['test_mask'])
    ##gest_idxs = [14,15,16,17,18]
    gest_idxs = [13, 14, 15, 16, 17]
    for i in range(train_label.shape[0]):
        #train_data[i,0] = train_data[i, 0][:, 0:-3]
        if train_label[i] in gest_idxs:
            train_label[i] = 13
    for i in range(test_label.shape[0]):
        #test_data[i, 0] = test_data[i, 0][:, 0:-3]
        if test_label[i] in gest_idxs:
            test_label[i] = 13
    print(np.min(train_label), np.max(train_label))
    print(np.min(test_label), np.max(test_label))
    print("Data loaded!!")

    #define model
    model = LSTMPredictor(args.feat_dim, args.n_hidden, args.n_class, args.max_length, args.n_batch)
    #if args.use_pretrain:
    #    model.load_state_dict(pretrain['state_dict'], strict=0)
    if args.use_gpu:
        model = model.cuda()
        model = nn.DataParallel(model, device_ids=None)

    # Data loading code
    ###DATABASE LOADER
    train_dataset = pose_data(train_data, train_label, args.max_length, train_mask, 0)
    test_dataset = pose_data(test_data, test_label, args.max_length, test_mask, args.max_length)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.n_batch, shuffle=True,
        num_workers=args.workers, pin_memory=True)

    val_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.n_batch, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # define loss function (criterion) and optimizer
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(train_dataset.weights).float())
    if args.use_gpu:
        criterion = criterion.cuda()

    optimizer = torch.optim.SGD(model.parameters(), args.learning_rate,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    cudnn.benchmark = True

    for epoch in range(args.start_epoch, args.num_epochs+1):

        adjust_learning_rate(optimizer, epoch, args, freq=args.epoch_size)

        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, args)
        print '\n'

        if epoch%10 == 0:
            # evaluate on validation set
            (prec1, probs, test_out, target) = validate(val_loader, model, criterion, args)
            print '\n'

            # remember best prec@1 and save checkpoint
            is_best = prec1 > best_prec1
            best_prec1 = max(prec1, best_prec1)
            #save_checkpoint({
            #    'epoch': epoch + 1,
            #    'arch': args.arch,
            #    'state_dict': model.state_dict(),
            #    'best_prec1': best_prec1,
            #    'optimizer' : optimizer.state_dict(),
            #}, is_best)

    scipy.io.savemat(os.path.join(output_dir, 'lstm_res_last_hidden2.mat'),{'classes': test_out, 'probs': probs, 'target': target})
    save_checkpoint({
        'epoch': epoch + 1,
        'arch': args.arch,
        'state_dict': model.state_dict(),
        'best_prec1': best_prec1,
        'optimizer' : optimizer.state_dict(),
    }, is_best, filename=os.path.join(output_dir, 'checkpoint_last_hidden2.pth'))


def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to train mode
    model.train()

    end = time.time()
    for i, (input, length, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.use_gpu:
            input = input.cuda(async=True)
            length = length.cuda(async=True)
            target = target.cuda(async=True)

        length, perm_idx = length.sort(0, descending=True)
        input = input[perm_idx]
        target = target[perm_idx]

        # compute output
        output = model(input, length)
        loss = criterion(output, target)
        if torch.isnan(loss):
            asd=0
        # _, pred = output.topk(1, 1, True, True)
        # print(target[0])


        # measure accuracy and record loss
        prec1, prec5 = accuracy(output.data, target, topk=(1, 2))
        losses.update(loss.data.item(), input.size(0))
        top1.update(prec1[0].item(), input.size(0))
        top5.update(prec5[0].item(), input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), args.grad_clip)
        #grad = [p.grad for p in list(model.parameters())]
        #params = list(model.parameters())
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                   epoch, i, len(train_loader), batch_time=batch_time,
                   data_time=data_time, loss=losses, top1=top1, top5=top5))


def validate(val_loader, model, criterion, args):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()

    with torch.no_grad():
        probs = []
        test_out = []
        output_buffer = []
        previous_video_id = ''
        previous_target = ''
        test_results = {'results': {}}
        for i, (input, length, target, video) in enumerate(val_loader):

            if args.use_gpu:
                input = input.cuda(async=True)
                length = length.cuda(async=True)
                target = target.cuda(async=True)

            length, perm_idx = length.sort(0, descending=True)
            input = input[perm_idx]
            target = target[perm_idx]

            # compute output
            output = model(input,length)
            loss = criterion(output, target)
            # print(target[0], output[0])

            output = unsort(output.cpu(), perm_idx)
            target = unsort(target.cpu(), perm_idx)
            output = F.softmax(output,dim=1)

            for j in range(output.size(0)):
                if not (i == 0 and j == 0) and video[j] != previous_video_id:
                    calculate_video_results(output_buffer, previous_video_id, previous_target, test_results, 1)
                    output_buffer = []
                output_buffer.append(output[j].data.cpu())
                previous_target = target[j]
                previous_video_id = video[j]

            # measure accuracy and record loss
            #prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
            losses.update(loss.data.item(), input.size(0))
            #top1.update(prec1[0], input.size(0))
            #top5.update(prec5[0], input.size(0))

            #_, pred = output.topk(1, 1, True, True)
            #probs.append(output.cpu().numpy())
            #test_out.append(pred.cpu().numpy())
            # print(pred)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            #if i % args.print_freq == 0:
            #    print('Test: [{0}/{1}]\t'
            #          'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
            #          'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
            #          'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
            #          'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
            #           i, len(val_loader), batch_time=batch_time, loss=losses,
            #           top1=top1, top5=top5))

    calculate_video_results(output_buffer, previous_video_id, previous_target, test_results, 1)

    new_output = []
    new_target = []
    for j in range(len(test_results['results'])):
        new_target.append(test_results['results'][j][0]['target'].item())
        new_output.append(test_results['results'][j][0]['aver_scores'].numpy())

    new_target = torch.tensor(new_target)
    new_output = torch.tensor(np.asarray(new_output))
    prec1, prec5 = accuracy(new_output, new_target, topk=(1, 2))
    top1.update(prec1[0].item(), new_target.size(0))
    top5.update(prec5[0].item(), new_target.size(0))

    _, pred = new_output.topk(1, 1, True, True)
    probs.append(new_output.cpu().numpy())
    test_out.append(pred.cpu().numpy())


    print('TestAll: [{0}/{1}]\t'
          'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
          'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
          'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
          'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
        i, len(val_loader), batch_time=batch_time, loss=losses,
        top1=top1, top5=top5))

    print(' * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'
          .format(top1=top1, top5=top5))

    return (top1.avg, probs, test_out, new_target.cpu().numpy())

def adjust_learning_rate(optimizer, epoch, args, freq=300):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    if (epoch-1)%freq == 0:
        lr = args.learning_rate * (0.1**((epoch-1)/freq))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    #if is_best:
    #    shutil.copyfile(filename, 'model_best.pth.tar')

if __name__ == '__main__':
    main()
