from __future__ import division
import json
import os
import sys
import numpy as np
import pandas as pd
import scipy.misc
import scipy.io
import glob
from scipy.ndimage.morphology import grey_erosion

json_path = sys.argv[1]
csv_path = sys.argv[2]
if not (os.path.isdir(csv_path)):
    os.makedirs(csv_path, )
depth_path = sys.argv[3]

# Year 1
# vid_width = 480
# vid_height = 848
# fy = 612.5313
# fx = 612.5772
# cy = 430.5249
# cx = 239.3760

# Year 2
vid_width = 480
vid_height = 640
fy = 613.5378418
fx = 613.47937012
cy = 327.0335083
cx = 241.97584534

empty = [-1] * 25 * 3

for path in next(os.walk(json_path))[1]:
    print(path)
    if path.endswith("_cameraback_audio_compr"):
        path_ = path.replace("_cameraback_audio_compr", '')
        video_depth_path = os.path.join(depth_path, path_, 'camera_back_depth')
    else:
        video_depth_path = os.path.join(depth_path, path, 'camera_back_depth')
    num_depth_files = len(glob.glob1(video_depth_path, '*.png'))
    keypoints = list()
    times = list()
    count = 0
    if os.path.isfile(os.path.join(csv_path, path) + ".csv"):
        continue
    save_file = open(os.path.join(csv_path, path) + ".csv", "w")
    for file_name in [f for f in os.listdir(os.path.join(json_path, path)) if f.endswith(".json")]:
        if count % 5000 == 0:
            print file_name, count
        count += 1
        file_id = int(file_name.split('_')[-2])
        json_file = open(os.path.join(os.path.join(json_path, path), file_name))
        data = json.load(json_file)
        frame_keypoints = list()
        # save_file.write("%d,"%(int(file_id)))
        best_score = 1e9
        best_pose = None
        for p, person in enumerate(data['people']):
            new_pose = person['pose_keypoints_2d']
            # if (max(new_pose[2::3]) > 0.1):
            # frame_keypoints.append(new_pose)
            num_valid = 0
            mean_x = 0
            for i in range(25):
                if new_pose[3 * i + 2] > 0.01:
                    mean_x += new_pose[3 * i]
                    num_valid += 1
            if num_valid > 0:
                mean_x /= num_valid
            score = abs(mean_x - vid_width)
            if score < best_score:
                best_score = score
                best_pose = new_pose
        if not best_pose:
            best_pose = empty
        json_file.close()

        # print os.path.join('../depth/', path, '{:06d}.png'.format(file_id))
        # print os.path.join('../depth/', path[:-4], '{:06d}.png'.format(file_id))
        kernel = np.ones((5, 5), np.uint8)
        # print min(file_id+1,num_depth_files)

        ## Year 1
        # depth = scipy.misc.imread(os.path.join(depth_path, path, 'camera1_depth/depth_image{:06d}.png'.format(min(file_id+1,num_depth_files))))
        # depth_minmax = scipy.io.loadmat(os.path.join(depth_path, path, 'camera1_depth/depth_minmax{:06d}.mat'.format(min(file_id + 1, num_depth_files))))

        ## Year 2
        depth = scipy.misc.imread(os.path.join(
            video_depth_path, 'depth_image{:06d}.png'.format(min(file_id + 1, num_depth_files))
        ))
        depth_minmax = scipy.io.loadmat(os.path.join(
            video_depth_path, 'depth_minmax{:06d}.mat'.format(min(file_id + 1, num_depth_files))
        ))

        depth = np.single(depth)
        depth = depth / depth.max()
        depth = np.round(depth * depth_minmax['depth_max'][0][0] + depth_minmax['depth_min'][0][0])
        depth = np.rot90(depth, 3)
        win_minus = 2
        win_plus = win_minus + 1
        for i in range(25):
            if best_pose[3 * i + 2] > 0 and best_pose[3 * i] < vid_width and best_pose[3 * i + 1] < vid_height:
                depth_tmp = depth[
                            int(round(best_pose[3 * i + 1] - win_minus)):int(round(best_pose[3 * i + 1] + win_plus)),
                            int(round(best_pose[3 * i] - win_minus)):int(round(best_pose[3 * i] + win_plus))]
                depth_tmp = depth_tmp[depth_tmp != 0]
                if (depth_tmp.size != 0):
                    mean_depth = np.median(depth_tmp)
                    best_pose[3 * i + 2] = mean_depth
                else:
                    best_pose[3 * i + 2] = np.nan
            else:
                best_pose[3 * i + 2] = np.nan

        pose_3d = []
        for i in range(25):
            if not (np.isnan(best_pose[3 * i + 2])):
                # if best_pose[3*i+2] > 0:
                pose_3d.append((best_pose[3 * i] - cx) * best_pose[3 * i + 2] / fx)  # X
                pose_3d.append((best_pose[3 * i + 1] - cy) * best_pose[3 * i + 2] / fy)  # Y
                pose_3d.append(best_pose[3 * i + 2])  # Z
            else:
                # pose_3d.append(best_pose[3*i])
                # pose_3d.append(best_pose[3*i+1])
                # pose_3d.append(best_pose[3*i+2])
                pose_3d.append(np.nan)
                pose_3d.append(np.nan)
                pose_3d.append(np.nan)
        keypoints.append(pose_3d)
        times.append(int(file_id))

    df = pd.DataFrame(keypoints, index=times).sort_index()

    df.to_csv(os.path.join(csv_path, path) + '.csv', header=False, index=False)
