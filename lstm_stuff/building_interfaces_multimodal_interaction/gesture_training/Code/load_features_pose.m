function f = load_features_pose(clip, params)

f = parload(fullfile(params.paths.features, clip.name));

end