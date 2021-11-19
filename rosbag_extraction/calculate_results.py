from __future__ import division
import json
import os
import cv2
from datetime import datetime as dt
import math
import sys
from pandas import value_counts
import numpy as np
import pandas as pd
import scipy.misc
import scipy.io
import glob
from scipy.ndimage.morphology import grey_erosion
from sklearn.metrics import confusion_matrix
import seaborn as sn
import pandas as pd
import matplotlib.pyplot as plt

videos_path = "/media/rmt1/iwalk/videos/"
# annotation_path = "/media/rmt1/iwalk/annotation/video_srt/carers"
annotation_path = "/media/rmt1/iwalk/annotation/video_srtf"
reject_actions = ['WeightMoves', 'StepsHigh', 'Standing-still', 'HandOpen']
# reject_actions = ['WeightMoves', 'StandUpPrep', 'StandUp', 'SitDown']
#reject_actions = []

annotation_files = [f for f in os.listdir(annotation_path) if os.path.isfile(os.path.join(annotation_path, f)) and
                    os.path.join(annotation_path, f).endswith('.srt')]
basenames = [os.path.splitext(f)[0] for f in annotation_files]
basenames.sort()
annotation_files.sort()
total_correct = 0
total_count = 0
total_total_count = 0
count = 0
ground_truth_ALL = []
predicted_ALL = []

per_action_correct = dict()
per_action_count = dict()
for i, video in enumerate(basenames):
    print(video)
    if "validation_2020-06-29-12-36-18" in video:
        continue


    # Read video_length and fps
    video_path = os.path.join(videos_path, video.replace("_cameraback_audio_compr", ""))
    cap = cv2.VideoCapture(os.path.join(video_path, video + ".mp4"))
    vid_length = int(cap.get(cv2.cv.CV_CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.cv.CV_CAP_PROP_FPS))  # OpenCV < 3 # fps2 = int(cap.get(cv2.CAP_PROP_FPS)) # OpenCV >= 3
    cap.release()

    # Read annotation
    with open(os.path.join(annotation_path, annotation_files[i]), "r") as af:
        annotation = [line.strip('\n') for line in af.readlines()]
        annotation = [line.split(" ") for line in annotation if line]
        start_frames_gt = np.array([int(tmp[0]) for tmp in annotation])
        end_frames_gt = np.array([int(tmp[1]) for tmp in annotation])
        ground_truth = [tmp[2] for tmp in annotation]
        #ground_truth = [x if x != 'Standing-still' else 'Walking' for x in ground_truth]
        # print annotation

    # Read results
    results_file = os.path.join(video_path, "results", "action_results.txt")
    with open(results_file, "r") as rf:
        results_all = [line.strip('\n') for line in rf.readlines()]
        results_all = [line.split(" ") for line in results_all if line]
        utc_time = [tmp[0].split('\t')[0] for tmp in results_all]
        sec = [float(tmp.split(":")[0])*3600 + float(tmp.split(":")[1])*60 + float(tmp.split(":")[2]) for tmp in utc_time]
        predicted_frames = np.array([max(min(math.ceil(time_sec*(fps)), vid_length), 1) for time_sec in sec])
        predicted_labels = [tmp[1] for tmp in results_all]
        #predicted_labels = [x if x != 'Standing-still' else 'Walking' for x in predicted_labels]
        predicted_labels = np.array(predicted_labels)
    
    correct = 0
    num_actions = 0
    for i in range(len(ground_truth)):
        total_total_count += 1
        if end_frames_gt[i] > predicted_frames.max():
            continue
        if ground_truth[i] in reject_actions:
            continue
        predicted_frames_in_interval = np.where((predicted_frames > start_frames_gt[i]-20) & (predicted_frames < end_frames_gt[i]+20))[0]
        # predicted_labels_in_interval = [predicted_labels[l] for l in predicted_frames_in_interval]
        predicted_labels_in_interval = predicted_labels[predicted_frames_in_interval]
        correct_frames_idx = [predicted_frames_in_interval[ci] for ci in range(predicted_frames_in_interval.size) if predicted_labels_in_interval[ci] == ground_truth[i]]
        if predicted_frames_in_interval.size ==0:
            pass
        a, b = np.unique(predicted_labels_in_interval, return_counts=True)
        predicted_as = a[b.argmax()]
        if predicted_as in reject_actions:
            continue
        ground_truth_ALL.append(ground_truth[i])
        predicted_ALL.append(predicted_as)
        if len(correct_frames_idx)/predicted_frames_in_interval.size >= 0.6:
            correct += 1
            total_correct += 1
            try:
                per_action_correct[predicted_as] += 1
            except KeyError:
                per_action_correct[predicted_as] = 1
        # print(ground_truth[i], predicted_as)
        try:
            per_action_count[predicted_as] += 1
        except KeyError:
            per_action_count[predicted_as] = 1
        num_actions += 1
        total_count += 1

    count += 1
    if num_actions == 0:
        print("ZERO ACTIONS!")
        continue
    print("p%d: %f" %(count, float(correct)/num_actions))
print(per_action_correct)
print(per_action_count)
print(float(total_correct)/total_count)
print(total_count)
print(total_total_count)



# Create confusion matrix
# unique_actions = list(set(ground_truth_ALL))
# unique_action_labels = range(1,len(unique_actions)+1)
# unique_actions_dict = dict(zip(unique_actions, unique_action_labels))
# ground_truth_ALL = [unique_actions_dict[i] for i in ground_truth_ALL]
# predicted_ALL = [unique_actions_dict[i] for i in predicted_ALL]
#
# cm = confusion_matrix(ground_truth_ALL, predicted_ALL, labels = unique_action_labels)
# cm = cm / cm.astype(np.float).sum(axis=1)
# cm = cm.round(2)
# df_cm = pd.DataFrame(cm, range(8), range(8))
# df_cm = pd.DataFrame(cm, index=unique_action_labels, columns=unique_action_labels)
# plt.figure(figsize=(10,7))
# sn.set(font_scale=1.4) # for label size
# # sn.heatmap(df_cm, cmap='Greys', annot=True, annot_kws={"size": 16}) # font size
# hm = sn.heatmap(df_cm, cmap='Greys', annot=True, cbar=False) # font size
# hm.set_yticklabels(hm.get_yticklabels(), rotation=0)
#
# plt.savefig('cm.png')
# plt.show()
# print(unique_actions_dict)
#




