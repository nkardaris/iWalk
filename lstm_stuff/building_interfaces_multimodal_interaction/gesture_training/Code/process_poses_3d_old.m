function [joints] = process_poses_3d(pose,feat_dim,depth_im,camera_info)

depth = double(depth_im(0+1:424,150+1:420));
K = reshape(camera_info.K,[3 3])';
fx = K(1,1);
fy = K(2,2);
cx = K(1,3);
cy = K(2,3);


if isempty(pose.subset)
    joints = zeros(1,feat_dim);
    return;
end

[~,sub_ind]=sort(pose.subset(:,20),'descend');

sub_pose = pose.subset(sub_ind(1),:);

for i=1:length(sub_pose)-2
    if (sub_pose(i)==-1)
        joint2d(i,:) = zeros(1,2);
    else
        joint2d(i,:)=pose.candidate(sub_pose(i)+1,1:2);
    end
end

for i=1:size(joint2d,1)
    if (round(joint2d(i,1))~=0) && (round(joint2d(i,2))~=0)
        joint(i,3) = depth(round(joint2d(i,2)),round(joint2d(i,1)))/1000;
        joint(i,1) = (joint2d(i,1)-cx)*joint(i,3)/fx;
        joint(i,2) = (joint2d(i,2)-cy)*joint(i,3)/fy;
    else
        joint(i,3) = 0;
        joint(i,1) = 0;
        joint(i,2) = 0;
    end
end
joint([10 11 13 14 15 16 17 18],:) = [];
orig = repmat(joint(2,:),length(joint),1);
len_norm = norm(joint(6,:)-joint(3,:),2);

if sum(sum(orig~=0)) && (len_norm~=0)
    joint = (joint - orig)/len_norm;
    joint = joint';
    joints = joint(:);
else
    joints = zeros(1,feat_dim);
end


