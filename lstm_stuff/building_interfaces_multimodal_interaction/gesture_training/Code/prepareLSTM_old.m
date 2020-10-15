function [train_data,train_mask,train_label]=prepareLSTM(data,label,step,max_length,feat_num)

%feat_num=28;
%step = 4;
start_over=round(50/step);

train_data = zeros(length(data),max_length,feat_num);
train_mask = zeros(length(data),max_length);
train_label = zeros(length(data),1);

for i=1:length(data)
    if size(data{i},1)>max_length*step
        train_data(i,1:length(start_over:step:min(start_over+max_length-1,size(data{i},1))),:) = data{i}(start_over:step:min(start_over+max_length-1,size(data{i},1)),:);
        train_mask(i,:) = ones(1,max_length);
        train_label(i) = label(i)-1;
        %train_data_d(i,:,:) = simple_deltas(squeeze(train_data(i,:,:)));
    else
        train_data(i,1:length(1:step:size(data{i},1)),:) = data{i}(1:step:size(data{i},1),:);
        train_mask(i,1:length(1:step:size(data{i},1)) )= ones(1,length(1:step:size(data{i},1)));
        train_label(i) = label(i)-1;
        %train_data_d(i,:,:) = simple_deltas(squeeze(train_data(i,:,:)));
    end
end
%train_data = train_data_d;