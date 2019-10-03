from __future__ import division
import json
import os
import sys
import numpy as np
import pandas as pd


json_path=sys.argv[1]
csv_path=sys.argv[2]
if not(os.path.isdir(csv_path)):
    os.makedirs(csv_path,)

vid_width = 480
vid_height = 848

empty = [-1]*25*3

for path in next(os.walk(json_path))[1]:
    print(path)
    #if os.path.isfile(path+".csv"):
    #    continue
    keypoints = list()
    times = list()
    count = 0
    save_file = open(os.path.join(csv_path,path)+"_flipped.csv","w")
    for file_name in [f for f in os.listdir(os.path.join(json_path,path)) if f.endswith(".json")]:
        if count%5000 == 0:
            print file_name, count
        count += 1
        file_id = int(file_name.split('_')[-2])
        json_file = open(os.path.join(os.path.join(json_path,path),file_name))
        data = json.load(json_file)
        frame_keypoints = list()
        #save_file.write("%d,"%(int(file_id)))
        best_score = 1e9
        best_pose1 = None
        best_pose2 = None
        for p, person in enumerate(data['people']):
            new_pose = person['pose_keypoints_2d']
            num_valid = 0
            mean_x = 0
            for i in range(25):
                if new_pose[3*i+2] > 0.01:
                    mean_x += new_pose[3*i]
                    num_valid += 1
            if num_valid > 0:
                mean_x /= num_valid
            score = abs(mean_x - vid_width)
            if score < best_score:
                best_score = score
                best_pose1 = person['hand_right_keypoints_2d']
                best_pose2 = person['hand_left_keypoints_2d']
        if not best_pose1:
            best_pose = empty
        json_file.close()

        pose_2d = []
        # right hand
        for i in range(21):
            if best_pose1:
                if best_pose1[3 * i + 2] > 0:
                    pose_2d.append(best_pose1[3 * i])  # X
                    pose_2d.append(best_pose1[3 * i + 1])  # Y
                else:
                    pose_2d.append(np.nan)
                    pose_2d.append(np.nan)
            else:
                pose_2d.append(np.nan)
                pose_2d.append(np.nan)
        # left hand
        for i in range(21):
            if best_pose2:
                if best_pose2[3 * i + 2] > 0:
                    pose_2d.append(best_pose2[3 * i])  # X
                    pose_2d.append(best_pose2[3 * i + 1])  # Y
                else:
                    pose_2d.append(np.nan)
                    pose_2d.append(np.nan)
            else:
                pose_2d.append(np.nan)
                pose_2d.append(np.nan)
        keypoints.append(pose_2d)
        times.append(int(file_id))

    df = pd.DataFrame(keypoints, index=times).sort_index()
    
    df.to_csv(os.path.join(csv_path,path)+'_flipped.csv', header=False, index=False)
