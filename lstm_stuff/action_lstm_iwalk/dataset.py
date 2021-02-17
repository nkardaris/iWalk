import torch
import torch.utils.data as data
from numpy import zeros_like, asarray, concatenate, expand_dims
import numpy as np
import random


class ZeroPadding(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, frame_indices):
        out = frame_indices

        while out.shape[0] < self.size:
            out = concatenate((out,zeros_like(out[:1])), axis=0)

        return out
        
class LoopPadding(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, frame_indices):
        out = frame_indices

        while out.shape[0] < self.size:
            for index in out:
                if out.shape[0] >= self.size:
                    break
                out = concatenate((out, expand_dims(index, axis=0)), axis=0)

        return out


class TemporalBeginCrop(object):
    """Temporally crop the given frame indices at a beginning.

    If the number of frames is less than the size,
    loop the indices as many times as necessary to satisfy the size.

    Args:
        size (int): Desired output size of the crop.
    """

    def __init__(self, size):
        self.size = size

    def __call__(self, frame_indices):
        out = frame_indices[:self.size]

        for index in out:
            if len(out) >= self.size:
                break
            out.append(index)

        return out


class TemporalCenterCrop(object):
    """Temporally crop the given frame indices at a center.

    If the number of frames is less than the size,
    loop the indices as many times as necessary to satisfy the size.

    Args:
        size (int): Desired output size of the crop.
    """

    def __init__(self, size):
        self.size = size

    def __call__(self, frame_indices):
        """
        Args:
            frame_indices (list): frame indices to be cropped.
        Returns:
            list: Cropped frame indices.
        """

        center_index = len(frame_indices) // 2
        begin_index = max(0, center_index - (self.size // 2))
        end_index = min(begin_index + self.size, len(frame_indices))

        out = frame_indices[begin_index:end_index]

        for index in out:
            if len(out) >= self.size:
                break
            out.append(index)

        return out


class TemporalRandomCrop(object):
    """Temporally crop the given frame indices at a random location.

    If the number of frames is less than the size,
    loop the indices as many times as necessary to satisfy the size.

    Args:
        size (int): Desired output size of the crop.
    """

    def __init__(self, size):
        self.size = size

    def __call__(self, frame_indices):
        """
        Args:
            frame_indices (list): frame indices to be cropped.
        Returns:
            list: Cropped frame indices.
        """

        rand_end = max(0, len(frame_indices) - self.size - 1)
        begin_index = random.randint(0, rand_end)
        end_index = min(begin_index + self.size, len(frame_indices))

        out = frame_indices[begin_index:end_index]

        for index in out:
            if len(out) >= self.size:
                break
            out.append(index)

        return out


class pose_data(data.Dataset):

    def __init__(self,
                 data_all,
                 label_all,
                 max_length=100,
                 mask=[],step=0):

        self.data = []
        self.length = []
        self.target = []
        self.indexes = []
        self.max_length = max_length
        self.step = step
        self.random_crop = TemporalRandomCrop(self.max_length)
        self.zero_pad = ZeroPadding(self.max_length)

        print('--- DEBUGGING ---')
        #print(data_all)
        print(len(data_all))
        print([data_all[i].shape for i in range(10)])
        print(len(label_all))
        print([label_all[i] for i in range(10)])

        print('SOSOOSOSOOSS')
        print(sorted(list(set(label_all))))

        self.data = data_all
        for i in range(len(data_all)):
            #self.data.append(np.double(data_all[i][0]))    # TODO changed this
            #self.data.append(data_all[i])
            #self.length.append(data_all[i][0].shape[0])    # TODO also this
            self.length.append(self.data[i].shape[0])
            #self.length.append(sum(mask[i]>0))
            #self.indexes.append(asarray(range(0,data_all[i][0].shape[0]))) # TODO also this
            self.indexes.append(asarray(range(0, self.length[-1])))
            #self.target.append(label_all[i][0]) # TODO - labels are 1D, right?
            self.target.append(label_all[i])

        self.total_number = len(label_all)
        self.class_num = np.empty(np.max(label_all)+1)
        self.weights = np.empty(np.max(label_all) + 1)
        for i in range(np.max(label_all)+1):
            self.class_num[i] = np.sum(label_all==i)
            if self.class_num[i]!=0:
                self.weights[i] = self.total_number / self.class_num[i]
            else:
                self.weights[i] = 1

        if step!=0:
            data_seg=[]
            length_seg=[]
            target_seg=[]
            indexes_seg = []
            video_seg = []
            for i in range(0, len(self.length)):
                for j in range(0, self.length[i], step):
                    indexes1 = asarray(range(j,min(j+max_length,self.length[i])))
                    data1 = self.data[i][indexes1]
                    length1 = np.size(data1,0)
                    target1 = self.target[i]
                    video1 = i
                    data_seg.append(data1)
                    length_seg.append(length1)
                    target_seg.append(target1)
                    indexes_seg.append(indexes1)
                    video_seg.append(video1)

            self.data = data_seg
            self.length = length_seg
            self.target = target_seg
            self.indexes = indexes_seg
            self.video = video_seg

    def __getitem__(self, index):

        if self.length[index]>self.max_length:
            cur_indexes = self.random_crop(self.indexes[index])
            length = self.max_length
            input = self.data[index][cur_indexes,:]
            target = self.target[index]
        else:
            length = self.length[index]
            input = self.zero_pad(self.data[index])
            target = self.target[index]

        input = torch.from_numpy(input).float()
        length = torch.tensor(length, dtype=torch.int64)
        target = torch.tensor(target, dtype=torch.int64)

        if self.step!=0:
            video = self.video[index]
            return input, length, target, video
        else:
            return input, length, target

    def __len__(self):
        return len(self.data)
