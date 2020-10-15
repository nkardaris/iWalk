function [train_data,train_label]=prepareLSTM3D2D(data,label,data2d)

for i=1:length(data)
    data{i} = simple_deltas(data{i});
    %data{i} = normalizeFeatures(data{i},'global');
    %train_data{i,1} = data{i};
    train_data{i,1} = [data{i} data2d{i,1}];
    train_label(i,1) = label(i)-1;
end