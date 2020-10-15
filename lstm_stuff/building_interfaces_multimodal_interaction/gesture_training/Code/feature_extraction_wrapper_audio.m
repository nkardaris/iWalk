function f = feature_extraction_wrapper_audio(params, db_params)

params.features.frame_stride=params.data_post_process.frame_stride;

for c=1:length(db_params.clips)
    fprintf('Compute pose features for clip:%d ... ',c);
    clip = db_params.clips(c);
    f = extractFeatures_audio(clip, params.features);
    fprintf('Number of pose frames:%d\n',length(f{1}));
    clip_len(c) = length(f{1});
    audiowrite(fullfile(params.paths.features, [clip.name '.wav']), f{1}, f{2}, 'BitsPerSample',16)
    %parsave(fullfile(params.paths.features, clip.name), f);
end

fprintf('Number of pose frames: min=%d, max=%d\n', min(clip_len), max(clip_len));

end