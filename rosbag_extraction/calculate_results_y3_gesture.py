import sys
import os
import random
from sklearn.metrics import confusion_matrix
import seaborn as sn
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def main(args):
    full_list_file = '/home/nikos/code/iWalk/rosbag_extraction/full_list_y3'
    output_dir = "/media/rmt2/iwalk_temp_extraction/gt_res"
    fps = 30
    # actions_dict = ['Sitted', 'StandUpPrep', 'StandUp', 'SitDown', 'Walking', 'StandingStill', 'HandCross',
    #                 'HandCrossTurn', 'HandOpenTurn', 'HandOpen', 'WeightMoves', 'StepsHigh', 'TurnStanding', 'Gesture',
    #                 'ComeCloser', 'WantStandUp', 'WantSitDown', 'Halt']
    actions_dict = ['Sitted', 'StandUpPrep', 'Walking', 'StandingStill', 'HandCross',
                    'HandCrossTurn', 'HandOpenTurn', 'HandOpen', 'TurnStanding', 'StandUpPrep', 'StandUp']

    predictions_counter = 0
    correct_predictions_counter = 0
    per_action_correct = dict.fromkeys(actions_dict, 0)
    per_action_count = dict.fromkeys(actions_dict, 0)
    ground_truth_ALL = []
    predicted_ALL = []

    #  Read video list
    full_list = []
    with open(full_list_file) as file_list:
        for line in file_list.readlines():
            elements = line.strip('\n').split(' ')
            if len(elements) > 3 and elements[4] == 'gesture':  # Processing ACTIONS only !!!!!!!!!!!!!!!!!!
                (dirName, fileName) = os.path.split(elements[1])
                (fileBaseName, fileExtension) = os.path.splitext(fileName)
                output_video = os.path.join(output_dir, fileBaseName + "_gt+res.avi")
                results_file = os.path.join(dirName, 'results/action_results.txt')
                if not os.path.exists(results_file):
                    continue
                full_list.append({'subject': elements[0], 'video_file': elements[1], 'eaf': elements[2], 'srt': elements[3],
                                  'output_video': output_video, 'results_file': results_file, 'type': elements[4]})
                # print(full_list[-1])
                if not os.path.exists(full_list[-1]['eaf']) or not os.path.exists(full_list[-1]['video_file']):
                    print("{}: There is a problem here.".format(elements[1]))

    # full_list = [full_list[2]]
    for video in full_list:
        video_file = video['video_file']
        srt_file = video['srt']
        results_file = video['results_file']
        output_video = video['output_video']


        # Processing annotations and results
        gt = []
        with open(srt_file) as f:
            for line in f.readlines():
                gt.append({'start': int(line.split()[0]), 'end': int(line.split()[1]), 'action': line.split()[2]})
        results = []
        with open(results_file) as f:
            for line in f.readlines():
                elements = line.strip('\n').replace('\t', ' ').split(' ')
                if len(elements[2]) > 0:
                    timestamp = elements[0]
                    seconds = float(timestamp.split(":")[0]) * 3600 + float(timestamp.split(":")[1]) * 60 + float(timestamp.split(":")[2])
                    frame = int(seconds * fps)
                    # if 'Non' in elements:
                    #     results.append({'time_in_sec': seconds, 'frame': frame, 'action': 'Non Gesture'})
                    if 'Non' not in elements:
                        results.append({'time_in_sec': seconds, 'frame': frame, 'action': 'Gesture'})
        # results_frame_numbers = [r['frame'] for r in results]
        prev_frame = -1000
        num_gestures_recognized = 0
        for res in results:
            if res['frame'] - prev_frame > 100:
                num_gestures_recognized += 1
            prev_frame = res['frame']


                # print("Read annotation and results")
        # num_gestures_recognized = len([res for res in results if res['action'] == 'Gesture'])
        if num_gestures_recognized > len(gt):
            false_positives = num_gestures_recognized - len(gt)
        else:
            false_positives = 0
        print('{} gt:{} recognized:{} false positives:{}'.format(video['subject'], len(gt), min(num_gestures_recognized, len(gt)), false_positives))

if __name__ == '__main__':
    main(sys.argv)

