function joints = extractPose(clip, params)

%% Set environmental variable
if isfield(params, 'libs') && exist(params.libs, 'file')
    ffmpeglibsPath = params.libs;
else
    ffmpeglibsPath = '/usr/local/lib/';
end

ldPath = getenv('LD_LIBRARY_PATH');
setenv('LD_LIBRARY_PATH',ffmpeglibsPath);

pose_dir = params.pose_dir;
depth_dir = params.depth_dir;

pose_files = dir([pose_dir clip.name '/Frames/*.mat']);

feat_dim = 13;
feat_dim = 2*feat_dim;

if ~isempty(pose_files)
    for i=1:length(pose_files)
        pose = load([pose_dir clip.name '/Frames/' pose_files(i).name]);
        [~, bag_name] = fileparts(clip.rosbag);
        %depth = load(sprintf('%s/%s/depth_raw%06.f.mat',depth_dir,bag_name,floor(clip.startFrame/params.frame_stride)+i-1));
        %camera_info =  load(sprintf('%s/%s/camera_info.mat',depth_dir,bag_name));
        %joints(i,:) = process_poses_3d(pose,feat_dim,depth.depth_raw,camera_info);
        joints(i,:) = process_poses(pose,feat_dim);
    end
else
    joints = zeros(1,feat_dim);
end