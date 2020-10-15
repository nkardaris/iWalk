function [] = runOnlineExperiment(config_file)
    params = config_parser(config_file);
    save(sprintf('%s_params.mat',params.basename),'params');
    if params.state < 0.5
        %post_process_data(params);
    
    end
    
    load(sprintf('%s_db_params.mat',params.basename));
    %db_params = configDataset_BM(params.dataset);
    %save(sprintf('%s_db_params.mat',params.basename),'db_params');

    if params.state < 1
        %feature_extraction_wrapper_pose(params, db_params);
    end

    params.paths.training_root = params.paths.training;
    params.paths.testing_root = params.paths.testing;
    params.paths.encodings_root = params.paths.encodings;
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
		checkPaths(params.paths.training, 'create');
        checkPaths(params.paths.testing, 'create');
        checkPaths(params.paths.encodings, 'create');

		%% Compute the Codebook
		if params.state<3			
            for i=1:length(training_clips)
				% extract features
				msg_size = fprintf('Loading features: clip %d/%d\n', i, length(training_clips)); 
				f{i,1} = load_features_pose(training_clips(i), params);
				%erase_msg(msg_size);
           end
		end

		%% Train LSTMs
        if params.state < 4
            step = 1;
            max_length = 100/step;
            feat_num = size(f{1},2);
            [train_data,train_mask,train_label]=prepareLSTM(f,db_params.annotation(train_ind),step,max_length,feat_num);
            clear f;
        end
        
        %mat2c(params.paths.training);
        
        %% Testing
        if params.test
            test_ind = splits(s).testing;
            testing_clips = db_params.clips(test_ind);

            for i=1:length(testing_clips)
                msg_size = fprintf('Testing clip %d/%d\n', i, length(testing_clips));
                % extract features
                f{i,1} = load_features_pose(testing_clips(i), params);
            end
            [test_data,test_mask,test_label]=prepareLSTM(f,db_params.annotation(test_ind),step,max_length,feat_num);
            clear f;
            %parsave(fullfile(params.paths.training, 'dataLSTM.mat'), train_data,train_mask,train_label, test_data,test_mask,test_label);
            save(fullfile(params.paths.training, 'dataLSTM_hd.mat'), 'train_data','train_mask','train_label', 'test_data','test_mask','test_label');
            %command = sprintf('python /home/pkoutras/Desktop/pose_gest/pose_lstm.py -i %s -o %s', params.paths.training, params.paths.training);
            %status = system(command);
            
            if 1
            load(fullfile(params.paths.training, 'lstm_res_hd.mat'));
            classes = classes +1;
            probs = squeeze(probs);
            accuracy = compute_accuracy(classes, db_params.annotation(test_ind));
            accuracy_all = accuracy_all + accuracy;
            confusion_matrix = confMatrix_multiclass(classes, db_params.annotation(test_ind), db_params.num.classes);
            parsave(fullfile(params.paths.testing, 'results_long.mat'), accuracy, confusion_matrix, classes, probs);
            end
        end
    end 
    fprintf('\nTotal Accuracy: %f\n',accuracy_all/length(splits)); 
end
