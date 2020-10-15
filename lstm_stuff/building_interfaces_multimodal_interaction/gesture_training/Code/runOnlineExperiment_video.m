function [] = runOnlineExperiment_video(config_file)
    params = config_parser(config_file);
    %save(sprintf('%s_params.mat',params.basename),'params');
    %load cadcam_legs_depth_params;
    %addpath(genpath('./'));
    %if params.state < 0.5
    %    post_process_data(params);
    %end
    
    db_params = configDataset_BM(params.dataset);
    %db_params = 1;%configDataset_BM(params.dataset);
    %save(sprintf('%s_db_params.mat',params.basename),'db_params');
    %load cadcam_legs_depth_db_params;
    %if params.state < 1
        video_extraction_wrapper(params, db_params);
    %end

    params.paths.training_root = params.paths.training;
    params.paths.testing_root = params.paths.testing;
    params.paths.encodings_root = params.paths.encodings;
    splits = db_params.splits;
    
    params.reuse.features = 1;
    
	for s=1:0%length(splits)
		print_dashed(splits(s).msg);
		train_ind = splits(s).training;
		training_clips = db_params.clips(train_ind);
		params.paths.training = fullfile(params.paths.training_root, splits(s).name);
        params.paths.testing = fullfile(params.paths.testing_root, splits(s).name);
        params.paths.encodings = fullfile(params.paths.encodings_root, splits(s).name);
		checkPaths(params.paths.training, 'create');
        checkPaths(params.paths.testing, 'create');
        checkPaths(params.paths.encodings, 'create');
        
        %% Testing
        if params.test
            test_ind = splits(s).testing;
            testing_clips = db_params.clips(test_ind);
        end
	end    
end
