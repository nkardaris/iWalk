function features = extractFeatures_audio(clip, params, varargin)

features = extractAudio(clip, params);  

end

function output = extractAudio(clip, params)

[y,Fs] = audioread(clip.rosbag);

output{1} = y(clip.startFrame:clip.endFrame);
output{2} = Fs;

end