function [train_data,train_label]=prepareLSTM3D2D(data,data2,label)

for i=1:length(data)
	min_length = min(size(data{i},1),size(data2{i},1));
    train_data{i,1} = [data{i}(1:min_length,:) data2{i}(1:min_length,:)];
    train_label(i,1) = label(i);
end