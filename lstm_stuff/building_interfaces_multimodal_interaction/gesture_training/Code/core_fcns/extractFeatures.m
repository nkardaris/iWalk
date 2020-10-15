function features = extractFeatures(clip, params, varargin)
switch params.type
    case 'DT'
        features = extractDT(clip, params);        
    otherwise
        error('Unrecognized feature: %s\n', params.type);
end
end

function features = extractDT(clip, params)

%% Set environmental variable
if isfield(params, 'libs') && exist(params.libs, 'file')
    ffmpeglibsPath = params.libs;
else
    ffmpeglibsPath = '/usr/local/lib/';
end

ldPath = getenv('LD_LIBRARY_PATH');
setenv('LD_LIBRARY_PATH',ffmpeglibsPath);

%% Depth to log
if 0
frames_path = fileparts(clip.frames);
path_input = frames_path;
path_out = fullfile(frames_path, 'logDepth');
fprintf('%s\n',path_out);
depth2log(path_input,path_out);
clip.frames = fullfile(path_out, 'image%06d.png');
end

%lines for video 
frames_path = fileparts(clip.frames);
clip.frames = fullfile(frames_path, 'video_decim.mp4');

%% Extract features

% note: segments are annotated starting from frame 1, DenseTrack
% counts frames starting from 0
if (params.frame_stride < 2)
	command = sprintf('%s %s -A %d -S %d -E %d -L %d -W %d -N %d -s %d -t %d ',...
    params.executable, clip.frames,  ...
    params.A, ...
	max(clip.startFrame-1,0), clip.endFrame -1,...
	params.L, params.W, params.N, params.s, params.t);
else
	command = sprintf('%s %s -A %d -S %d -E %d -L %d -W %d -N %d -s %d -t %d ',...
	params.executable, clip.frames,  ...
    params.A, ...
	max(floor(clip.startFrame/params.frame_stride)-1,0),  ...
	floor(clip.endFrame/params.frame_stride) -1,...
	params.L, params.W, params.N, params.s, params.t);
end
% file_size = extractfield(dir(clip.file), 'bytes')/(1024*1024); % file size in MB
[~, file_name] = fileparts(clip.rosbag);
temp_file = fullfile(params.path, sprintf('temp_%s', file_name));
command = sprintf('%s > %s', command, temp_file);
status = system(command);
cmdout = fopen(temp_file);
if status
    error('Error extracting features');
end

%% Parse features
format = repmat('%f\t', 1, 10+2*params.L+3*96+108); format = format(1:end-2);
f = textscan(cmdout, format);
if ~isempty(f)
    f = horzcat(f{:});
    features.info = f(:,1:10);
    for ii=1:length(params.descriptors)
        switch params.descriptors{ii}
            case 'Traj'
                features.Traj = f(:,11:10+2*params.L);
            case 'HOG'
                features.HOG = f(:,10+2*params.L+1:10+2*params.L+96);
            case 'HOF'
                features.HOF = f(:,10+2*params.L+96+1:10+2*params.L+96+108);
            case 'MBHx'
                features.MBHx = f(:,10+2*params.L+96+108+1:10+2*params.L+2*96+108);
            case 'MBHy'
                features.MBHy = f(:,10+2*params.L+2*96+108+1:10+2*params.L+3*96+108);
            case 'MBH'
                features.MBH = f(:,10+2*params.L+96+108+1:10+2*params.L+3*96+108);
            otherwise
                error('Unrecognized descriptor: %s\n', params.descriptors{ii})
        end
    end
end

fclose(cmdout);
delete(temp_file);

end
