function features = extractFeatures_pose(clip, params, varargin)

features = extractPose(clip, params);  

end

function joints = extractPose(clip, params)

body_points = importdata(clip.rosbag);
feat_dim = size(body_points,2);
%for jj=1:feat_dim-1
%    read_pattern = [read_pattern '%f,'];
%end
%read_pattern = [read_pattern '%f'];
%body_points = cell2mat(textscan(fopen(clip.rosbag),read_pattern));
    

[pathstr, name, ext] = fileparts(clip.rosbag);
points_flip_name = fullfile(pathstr,[name '_flipped' ext]);
body_points_flip = importdata(points_flip_name);
%body_points_flip = cell2mat(textscan(fopen(points_flip_name),read_pattern));


ii=1;
for i=clip.startFrame:clip.endFrame
    pose = body_points(max(i,1),:);
    joints{1}(ii,:) = process_poses(pose,feat_dim);
    pose = body_points_flip(max(i,1),:);
    joints{2}(ii,:) = process_poses(pose,feat_dim);
    ii = ii + 1;
end

end