function f = video_extraction_wrapper(params, db_params)

params.features.frame_stride=params.data_post_process.frame_stride;

fileID1 = fopen(sprintf('%s_orig.txt',params.basename),'w');
fileID2 = fopen(sprintf('%s_flip.txt',params.basename),'w');
fileID3 = fopen(sprintf('%s_rev.txt',params.basename),'w');
fileID4 = fopen(sprintf('%s_flip_rev.txt',params.basename),'w');

video_path1 = sprintf('/media/kinect/ssd-master/iSupport_cadcam_experiments/clips_videos/%s/videos_orig',params.basename);
mkdir(video_path1);
video_path2 = sprintf('/media/kinect/ssd-master/iSupport_cadcam_experiments/clips_videos/%s/videos_flip',params.basename);
mkdir(video_path2);
video_path3 = sprintf('/media/kinect/ssd-master/iSupport_cadcam_experiments/clips_videos/%s/videos_rev',params.basename);
mkdir(video_path3);
video_path4 = sprintf('/media/kinect/ssd-master/iSupport_cadcam_experiments/clips_videos/%s/videos_flip_rev',params.basename);
mkdir(video_path4);

for c=1:length(db_params.clips)
    clip = db_params.clips(c);
	if (params.features.frame_stride < 2)
		clip.startFrame = clip.startFrame-1;
		clip.endFrame = clip.endFrame-1;
	else
		clip.startFrame = max(floor(clip.startFrame/params.features.frame_stride)-1,0);
		clip.endFrame = floor(clip.endFrame/params.features.frame_stride) -1;
	end
    %% orig video
    video_path = video_path1;
    video_name = [video_path '/' clip.name];
    video_command = sprintf('python bagfile2jpeg.py -s %d -e %d -v 0 -f %d -r %d -o %s %s',...
        clip.startFrame, clip.endFrame, 0, 0, video_name, clip.frames);
    status = system(video_command);
    if status
        error('Error extracting frames form rosbags');
    end
    f=1;
    fprintf(fileID1,'path_orig/%s %d %d\n',clip.name,length(clip.startFrame:clip.endFrame),clip.class);
    %% flip video
    video_path = video_path2;
    video_name = [video_path '/' clip.name];
    video_command = sprintf('python bagfile2jpeg.py -s %d -e %d -v 0 -f %d -r %d -o %s %s',...
        clip.startFrame, clip.endFrame, 1, 0, video_name, clip.frames);
    status = system(video_command);
    if status
        error('Error extracting frames form rosbags');
    end
    f=1;
    fprintf(fileID2,'path_flip/%s %d %d\n',clip.name,length(clip.startFrame:clip.endFrame),clip.class);
    %% rev video
    video_path = video_path3;
    video_name = [video_path '/' clip.name];
    video_command = sprintf('python bagfile2jpeg.py -s %d -e %d -v 0 -f %d -r %d -o %s %s',...
        clip.startFrame, clip.endFrame, 0, 1, video_name, clip.frames);
    status = system(video_command);
    if status
        error('Error extracting frames form rosbags');
    end
    f=1;
    fprintf(fileID3,'path_rev/%s %d %d\n',clip.name,length(clip.startFrame:clip.endFrame),clip.class);
    %% flip rev video
    video_path = video_path4;
    video_name = [video_path '/' clip.name];
    video_command = sprintf('python bagfile2jpeg.py -s %d -e %d -v 0 -f %d -r %d -o %s %s',...
        clip.startFrame, clip.endFrame, 1, 1, video_name, clip.frames);
    status = system(video_command);
    if status
       error('Error extracting frames form rosbags');
    end
    f=1;
    fprintf(fileID4,'path_flip_rev/%s %d %d\n',clip.name,length(clip.startFrame:clip.endFrame),clip.class);
end
end