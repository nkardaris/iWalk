function [] = runOnlineExperiment_pose_fusion(config_file)
params = config_parser(config_file);
save(sprintf('%s_params.mat',params.basename),'params');

params.state=1;

%load(sprintf('%s_db_params.mat',params.basename));
db_params = configDataset_BM(params.dataset);
save(sprintf('%s_db_params.mat',params.basename),'db_params');

if params.state < 1
    feature_extraction_wrapper_pose(params, db_params);
end

params.paths.training_root = params.paths.training;
params.paths.testing_root = params.paths.testing;
params.paths.encodings_root = params.paths.encodings;
params.features.pose_dir_body3d_root = params.features.pose_dir_body3d;
params.features.pose_dir_legs_root = params.features.pose_dir_legs;
splits = db_params.splits;

params.reuse.features = 1;

accuracy_all = 0;
for s=1:length(splits)
    print_dashed(splits(s).msg);
    train_ind = splits(s).training;
    training_clips = db_params.clips(train_ind);
    params.paths.training = fullfile(params.paths.training_root, splits(s).name);
    params.paths.testing = fullfile(params.paths.testing_root, splits(s).name);
    params.paths.encodings = fullfile(params.paths.encodings_root, splits(s).name);
    params.features.pose_dir_body3d = fullfile(params.features.pose_dir_body3d_root, splits(s).name);
	params.features.pose_dir_legs = fullfile(params.features.pose_dir_legs_root, splits(s).name);
    checkPaths(params.paths.training, 'create');
    checkPaths(params.paths.testing, 'create');
    checkPaths(params.paths.encodings, 'create');
    
    %% Compute the Codebook
    if params.state<3
        for i=1:length(training_clips)
            % extract features
            msg_size = fprintf('Loading features: clip %d/%d\n', i, length(training_clips));
            f{i,1} = load_features_pose(training_clips(i), params);
            f_size(i) = size(f{i,1}{1},1);
            %erase_msg(msg_size);
        end
    end
    
    %% Train LSTMs
    if params.state < 4
        %step = 4;
        %orig_idx = 1;
        %[train_data{orig_idx},train_label{orig_idx}]=prepareLSTM(f,db_params.annotation(train_ind),step,orig_idx);
        %orig_idx = 2;
        %[train_data{orig_idx},train_label{orig_idx}]=prepareLSTM(f,db_params.annotation(train_ind),step,orig_idx);
        data_body = load(fullfile(params.features.pose_dir_body3d,'dataLSTM'));
		data_legs = load(fullfile(params.features.pose_dir_legs,'dataLSTM'));
        [train_data,train_label]=prepareLSTM_body_legs(data_body.train_data,data_legs.train_data,data_body.train_label);
        %train_data = [train_data{1}; train_data{2}];
        %train_label = [train_label{1}; train_label{2}];
        %train_data = [train_data{1}];
        %train_label = [train_label{1}];
        clear f;
    end
    
    %mat2c(params.paths.training);
    
    %% Testing
    if params.test
        test_ind = splits(s).testing;
        testing_clips = db_params.clips(test_ind);
        
        if params.state < 5
            for i=1:length(testing_clips)
                msg_size = fprintf('Testing clip %d/%d\n', i, length(testing_clips));
                % extract features
                f{i,1} = load_features_pose(testing_clips(i), params);
            end
            %step = 4;
            %orig_idx = 1;
            %[test_data{orig_idx},test_label{orig_idx}]=prepareLSTM(f,db_params.annotation(test_ind),step,orig_idx);
            %orig_idx = 2;
            %[test_data{orig_idx},test_label{orig_idx}]=prepareLSTM(f,db_params.annotation(test_ind),step,orig_idx);
	        data_body = load(fullfile(params.features.pose_dir_body3d,'dataLSTM'));
			data_legs = load(fullfile(params.features.pose_dir_legs,'dataLSTM'));
            [test_data,test_label]=prepareLSTM_body_legs(data_body.test_data,data_legs.test_data,data_body.test_label);
            %test_data = [test_data{1}; test_data{2}];
            %test_label = [test_label{1}; test_label{2}];
            %test_data = [test_data{1}];
            %test_label = [test_label{1}];
            clear f;
            if params.state<4
                save(fullfile(params.paths.training, 'dataLSTM.mat'), 'train_data','train_label', 'test_data','test_label');
                clear train_data train_label test_data test_label
            end
            %command = sprintf('python /home/pkoutras/Desktop/action_lstm/main.py -i %s -o %s', params.paths.training, params.paths.training);
            %status = system(command);
        end
        
        if params.state >= 5
            load(fullfile(params.paths.training, 'lstm_res_avg_1g.mat'));
            %load(fullfile(params.paths.training, 'dataLSTM.mat'))
            test_label = double(target)';
            classes = double(classes)' +1;
            probs = squeeze(probs);
            accuracy = compute_accuracy(classes, test_label+1);
            accuracy_all = accuracy_all + accuracy;
            confusion_matrix = confMatrix_multiclass(classes, test_label+1, db_params.num.classes);
            parsave(fullfile(params.paths.testing, 'results_long.mat'), accuracy, confusion_matrix, classes, probs);
        end
    end
end
fprintf('\nTotal Accuracy: %f\n',accuracy_all/length(splits));
end
