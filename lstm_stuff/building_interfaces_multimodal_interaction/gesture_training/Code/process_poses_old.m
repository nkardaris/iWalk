function [joints] = process_poses(pose,feat_dim)



if isempty(pose.subset)
    joints = zeros(1,feat_dim);
    return;
end

[~,sub_ind]=sort(pose.subset(:,20),'descend');

sub_pose = pose.subset(sub_ind(1),:);

for i=1:length(sub_pose)-2
    if (sub_pose(i)==-1)
        joint(i,:) = zeros(1,2);
    else
        joint(i,:)=pose.candidate(sub_pose(i)+1,1:2);
    end
end

%joint([10 11 13 14 15 16 17 18],:) = [];
joint([14 15 16 17 18],:) = [];
orig = repmat(joint(2,:),length(joint),1);
len_norm = norm(joint(6,:)-joint(3,:),2);

if sum(sum(orig~=0)) && (len_norm~=0)
    joint = (joint - orig)/len_norm;
    joint = joint';
    joints = joint(:);
else
    joints = zeros(1,feat_dim);
end


