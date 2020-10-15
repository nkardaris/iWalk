function [joints] = process_legs(pose,feat_dim)

if feat_dim<18
    dim = 2;
else
    dim = 3;
end

joint = reshape(pose, dim, 6)';
joint([1 3 4 6],:) = [];
feat_dim = size(joint,1)-1;
%feat_dim = size(joint,1);

orig_idx = 1;
orig = repmat(joint(orig_idx,:),size(joint,1),1);
%len_norm_idx = [13 10];
%len_norm = norm(joint(len_norm_idx(1),:)-joint(len_norm_idx(2),:),2);

if ~isnan(sum(orig(1,:))) %&& ~isnan(len_norm) && (len_norm~=0)
    joint = (joint - orig);
    %joint = (joint - orig)/len_norm;
    joint(orig_idx,:) = [];
    %joint(orig_idx,:) = orig(1,:);
    joint(isnan(joint)) = 0;
    joint = joint';
    joints = joint(:);
else
    joints = zeros(1,dim*feat_dim);
end

% joint(isnan(joint)) = 0;
% joint = joint';
% joints = joint(:);

