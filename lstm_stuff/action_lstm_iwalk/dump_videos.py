#!/usr/bin/python3

# Imports

import os
import time
import argparse

import multiprocess as mp

import cv2


# Functions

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


def parse_single_video(cap, target_dir, frame_fmt, cnt_lim=None):
    """
    Process a single video file, writing each frame to disk.
    """
    flag, frame = cap.read()
    cnt = 0
    while flag:
        path = os.path.join(target_dir, frame_fmt.format(cnt))
        cv2.imwrite(path, frame)
        cnt += 1
        flag, frame = cap.read()
        if cnt_lim:
            if cnt >= cnt_lim:
                break
    return 0


def parse_vl_core(cur_idx, path, tardir, frame_dir_fmt, frame_file_fmt, cnt_lims):
    cap = read_video(path)
    ret = -1
    try:
        cnt_lim = None
        if cnt_lims:
            cnt_lim = cnt_lims[cur_idx]

        # check/create the target directory
        video_parts = os.path.split(path)
        video_name = os.path.splitext(video_parts[-1])[0]
        tar_path = os.path.join(tardir, frame_dir_fmt.format(video_name))
        if not os.path.isdir(tar_path):
            os.mkdir(tar_path)

        ret = parse_single_video(cap, tar_path, frame_file_fmt, cnt_lim)
        return ret
    finally:
        cap.release()


def parse_video_list(video_paths, target_dirs, frame_dir_fmt, frame_file_fmt, cnt_lims=None):
    """
    Process a list of video files, writing all their frames to disk.
    """
    n_threads = min(mp.cpu_count()//2 + 2, len(video_paths))

    print('Parallel pool of {} workers starting...'.format(n_threads))
    
    pool = mp.Pool(n_threads)

    exec_args_list = []
    for i, (path, tardir) in enumerate(zip(video_paths, target_dirs)):
        exec_args_list.append((i, path, tardir, frame_dir_fmt, frame_file_fmt, cnt_lims))
    
    res = pool.starmap(parse_vl_core, exec_args_list)

    pool.close()
    pool.join()

    ret = sum(res)

    if (ret < 0):
        print('Processing complete, but some error(s) occurred: {}' \
                .format(ret))

    return ret


def get_video_list(root_path, recursive=False, \
        valid_exts=['.mp4', '.avi']):
    """
    Get list of files to parse from a root directory.
    """
    video_list = []
    for sub in os.listdir(root_path):
        sub_path = os.path.join(root_path, sub)
        if (os.path.isdir(sub_path)):
            if recursive:
                video_list.append(get_video_list(sub_path))
        elif (os.path.splitext(sub_path)[-1] in valid_exts):
            video_list.append(sub_path)

    return video_list


def execute(root_path, rec, target_dir, frame_dir_fmt, frame_file_fmt, exts, verbose):
    """
    Manager function for the execution of the logic
    """
    video_list = get_video_list(root_path, rec, exts)
    print('Found: {} video files'.format(len(video_list)))
    if verbose:
        print(video_list)

    if isinstance(target_dir, str):
        tardirs = [target_dir]*len(video_list)
    elif isinstance(target_dir, list):
        tardirs = target_dir
    assert len(tardirs) == len(video_list), \
            'Must have same number of output locations and videos.'
    
    print('Beginning to parse videos...')
    parse_video_list(video_list, tardirs, frame_dir_fmt, frame_file_fmt)
    print('DONE')


# Driver code

def main(args):
    start = time.time()
    execute(args.root_dir, args.recursive, args.tar_dir, args.frame_dir_fmt, args.frame_file_fmt, ['.mp4'], args.verbose)
    dtime = time.time() - start
    print('Execution finished in: {} secs'.format(dtime))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="""
    This script converts video files to frame lists.
    """)
    parser.add_argument('root_dir', help='root directory to search for video files')
    parser.add_argument('tar_dir', help='target root directory to output video files in')
    parser.add_argument('--frame_dir_fmt', '-d', default='{}_frames', help='string format for frame directory storage [default: {}_frames]')
    parser.add_argument('--frame_file_fmt', '-f', default='{:08d}.png', help='string format for frame filename storage [default: {:08d}.png]')
    parser.add_argument('--recursive', '-r', action='store_true', help='set to search subdirectories')
    parser.add_argument('--verbose', '-v', action='store_true', help='set to see more output')

    parser.set_defaults(recursive=False, verbose=False)
    
    args = parser.parse_args()

    main(args)












