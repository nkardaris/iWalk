import numpy as np
import torch

def calculate_video_results(output_buffer, video_id, target, test_results, num_classes):
    video_outputs = torch.stack(output_buffer)
    average_scores = torch.mean(video_outputs, dim=0)
    sorted_scores, locs = torch.topk(average_scores, k=num_classes)

    video_results = []
    for i in range(sorted_scores.size(0)):
        video_results.append({
            'aver_scores': average_scores,
            'label': locs[i].data.tolist(),
            'score': sorted_scores[i].data.tolist(),
            'target': target
        })

    test_results['results'][video_id.cpu().item()] = video_results

def unsort(s, r):
    original = torch.tensor(np.empty_like(s))
    #print original.type()
    for i, c in zip(r, s):
        original[i] = c.data
    return original


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res
