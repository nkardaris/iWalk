function [train_data,train_label]=prepareLSTM(data,label,step,feat_type)

for i=1:length(data)
    data{i}{feat_type} = simple_deltas(data{i}{feat_type});
    %data{i} = normalizeFeatures(data{i},'global');
    train_data{i,1} = data{i}{feat_type}(1:step:size(data{i}{feat_type},1),:);
    train_label(i,1) = label(i)-1;
end