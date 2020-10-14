import sys
import os
import code
import argparse
import subprocess


def main(args):
    
    parser = argparse.ArgumentParser(description="Run openpose for a list of videos.")
    parser.add_argument('video_list_file', metavar='list.txt', help='a text file in which every line has a file')
    parser.add_argument('output_path', metavar='/full/output/path/', help='Output path')
    parser.add_argument('--output_video_path', '-o', default=False, type=str,
                        help='output path where videos showing the skeleton will be saved')
    parser.add_argument('--openpose_bin', '-op', default="/home/nick/code/openpose/build/examples/openpose/openpose.bin", type=str, help='full path to openpose binary')
    parser.add_argument('--output_type', '-ot', default="json", type=str, choices=['json','yaml'], help='json | yaml')
    parser.add_argument('--openpose_dir',  default="/home/nick/code/openpose/", type=str, help='/full/dir/to/openpose/models')
    #parser.add_argument('--video_height', '-v_h', default='1080', type=str, help='video height')
    #parser.add_argument('--video_width', '-v_w', default='1920', type=str, help='video width')
    #parser.add_argument('--video_fps', '-fps', default='30', type=str, help='video height')
    
    # Parse arguments
    args = parser.parse_args()
    video_list_file = args.video_list_file
    output_path = args.output_path
    output_video_path = args.output_video_path
    openpose_bin = args.openpose_bin
    openpose_dir = args.openpose_dir


    print(video_list_file, output_path, output_video_path, openpose_bin)

    if not os.path.isdir(output_path):
        os.mkdir(output_path)
    if output_video_path:
        write_video = True
        if not os.path.isdir(output_video_path):
            os.mkdir(output_video_path)

    with open(video_list_file, "r") as video_list_file_fid:
        for video_fullpath in  video_list_file_fid.readlines():
            video_fullpath = video_fullpath.rstrip("\n\r")
            _, video_name = os.path.split(video_fullpath)
            video_base_name, _ = os.path.splitext(video_name)
            video_pose_out_path = os.path.join(output_path, video_base_name)

            if write_video:
                output_video_fullfile = os.path.join(output_video_path, video_base_name + ".avi")
                command = "%s --video %s --write_json %s --write_video %s --display 0 --tracking 0 --number_people_max 1 --num_gpu 2 --num_gpu_start 0;" \
                          % (openpose_bin, video_fullpath, video_pose_out_path, output_video_fullfile)
                # command = [openpose_bin, "--video", video_fullpath, "--write_json", video_pose_out_path,
                #            "--write_video", output_video_fullfile, "--display", "0", "--tracking", "0",
                #            "--number_people_max", "1", "--num_gpu", "2", "--num_gpu_start", "0"]
            else:
                command = "%s --video %s --write_json %s --display 0 --tracking 0 --number_people_max 1 --num_gpu 2 --num_gpu_start 0;" \
                          % (openpose_bin, video_fullpath, video_pose_out_path)
                # command = [openpose_bin, "--video", video_fullpath, "--write_json", video_pose_out_path,
                #            "--display", "0", "--tracking", "0", "--number_people_max", "1", "--num_gpu", "2",
                #            "--num_gpu_start", "0"]
            print(command)
            # subprocess.call(command, cwd=openpose_dir)




    # Configure output video and annotation file (if applies)
    # if output:
    #     (dirName, fileName) = os.path.split(output)
    #     (fileBaseName, fileExtension)=os.path.splitext(fileName)
    #     if not fileName:
    #         print("You did not specify output filename. Using the bagfile's base name.")
    #         (_, fileName) = os.path.split(bagfile)
    #         (fileBaseName, _)=os.path.splitext(fileName)
    #     output_video = os.path.join(dirName, fileBaseName + '.mp4')
    #     output_video_tmp = os.path.join(dirName, fileBaseName + '.avi')
    #     #print (dirName, fileName, fileBaseName, fileExtension)
    #     print(output_video)



if __name__ == '__main__':
    main(sys.argv)
