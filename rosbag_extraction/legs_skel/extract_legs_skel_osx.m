clear; clc; close all;

annot_path = '/Users/pkoutras/Desktop/openpose_videos/bath_cadcam_annotations_manual_srt';
vid_path = '/Users/pkoutras/Desktop/skel_legs_examples/';
out_path_2d = '/Users/pkoutras/Desktop/skel_legs_examples/leg2d_cam3/bath';
out_path_3d = '/Users/pkoutras/Desktop/skel_legs_examples/leg3d_cam3/bath';


file_list = dir(fullfile(annot_path,'*camera3.srt'));

for id=1:length(file_list)
    %% Define paths and files
    file_name = strsplit(file_list(id).name,'_');
    depth_path = fullfile(vid_path,file_name{1},'camera3_depth');
    file_2d = fullfile(out_path_2d,[file_name{1} '.csv']);
    f1 = fopen(file_2d,'w');
    file_3d = fullfile(out_path_3d,[file_name{1} '.csv']);
    f2 = fopen(file_3d,'w');
    file_2d_flip = fullfile(out_path_2d,[file_name{1} '_flipped.csv']);
    f3 = fopen(file_2d_flip,'w');
    file_3d_flip = fullfile(out_path_3d,[file_name{1} '_flipped.csv']);
    f4 = fopen(file_3d_flip,'w');
    fprintf('Process file: %s\n', file_name{1});
    aa = dir(fullfile(depth_path, '*.png'));
    bb=dir(fullfile(depth_path, '*.mat'));
    %% Parameters
    box_crop.crop_x = 50;
    box_crop.crop_y = 200;
    box_crop.len_x = 250;
    box_crop.len_y = 270;
    thresh_1=300;
    thresh_2=1500;
    %% iterate over frames
    for ii=1740:length(aa)
        if mod(ii,1000)==0
            fprintf('Process frame: %d from %d\n', ii, length(aa));
        end
        skel_points_3d = [];
        skel_points_2d = [];
        skel_points_3d_flip = [];
        skel_points_2d_flip = [];
        %% Pre-process Depth
        depth1=imread(fullfile(depth_path,aa(ii).name));
        minmax=load(fullfile(depth_path,bb(ii).name));
        [depth,depth_size] = process_depth_image(depth1,minmax,box_crop,thresh_1,thresh_2);
        %% Find Regions
        area_thresh(1)=5000;
        area_thresh(2)=25000;
        [labelMask,region] = findRegions(depth,area_thresh);
        %box_crop.crop_x = depth_size(2)-(box_crop.crop_x+box_crop.len_x-1);
        %% Process Regions to find two legs skeletons
        if ~isempty(region)
            if length(region)==1
                [p1,p2,skel] = processSingleRegion(labelMask,region,area_thresh);
            elseif length(region)==2
                [p1,p2,skel] = processDoubleRegions(labelMask,region);
            elseif length(region)>2
                [p1,p2,skel] = processNoRegions(labelMask);
            end
        else
            [p1,p2,skel] = processNoRegions(labelMask);
        end
        %% Convert to 3d points
        % Leg 1
        [p1_3d.up,p1_2d.up] = convert2dto3d(p1.up,depth,box_crop.crop_x,box_crop.crop_y);
        [p1_3d.middle,p1_2d.middle] = convert2dto3d(p1.middle,depth,box_crop.crop_x,box_crop.crop_y);
        [p1_3d.down,p1_2d.down] = convert2dto3d(p1.down,depth,box_crop.crop_x,box_crop.crop_y);
        % Leg 2
        [p2_3d.up,p2_2d.up] = convert2dto3d(p2.up,depth,box_crop.crop_x,box_crop.crop_y);
        [p2_3d.middle,p2_2d.middle] = convert2dto3d(p2.middle,depth,box_crop.crop_x,box_crop.crop_y);
        [p2_3d.down,p2_2d.down] = convert2dto3d(p2.down,depth,box_crop.crop_x,box_crop.crop_y);
        %% Find flipped points
        % Leg 1
        [p2_flip_3d.up,p2_flip_2d.up] = flip_points(p1_3d.up,p1_2d.up,depth_size);
        [p2_flip_3d.middle,p2_flip_2d.middle] = flip_points(p1_3d.middle,p1_2d.middle,depth_size);
        [p2_flip_3d.down,p2_flip_2d.down] = flip_points(p1_3d.down,p1_2d.down,depth_size);
        % Leg 2
        [p1_flip_3d.up,p1_flip_2d.up] = flip_points(p2_3d.up,p2_2d.up,depth_size);
        [p1_flip_3d.middle,p1_flip_2d.middle] = flip_points(p2_3d.middle,p2_2d.middle,depth_size);
        [p1_flip_3d.down,p1_flip_2d.down] = flip_points(p2_3d.down,p2_2d.down,depth_size);
        %% Store points
        % original
        skel_points_2d = [skel_points_2d; [p1_2d.up.x, p1_2d.up.y]; [p1_2d.middle.x, p1_2d.middle.y];...
            [p1_2d.down.x, p1_2d.down.y]; [p2_2d.up.x, p2_2d.up.y]; [p2_2d.middle.x, p2_2d.middle.y];...
            [p2_2d.down.x, p2_2d.down.y]];
        skel_points_3d = [skel_points_3d; [p1_3d.up.x, p1_3d.up.y, p1_3d.up.z]; [p1_3d.middle.x, p1_3d.middle.y, p1_3d.middle.z];...
            [p1_3d.down.x, p1_3d.down.y, p1_3d.down.z]; [p2_3d.up.x, p2_3d.up.y, p2_3d.up.z]; [p2_3d.middle.x, p2_3d.middle.y, p2_3d.middle.z];...
            [p2_3d.down.x, p2_3d.down.y, p2_3d.down.z]];
        % Flipped
        skel_points_2d_flip = [skel_points_2d_flip; [p1_flip_2d.up.x, p1_flip_2d.up.y]; [p1_flip_2d.middle.x, p1_flip_2d.middle.y];...
            [p1_flip_2d.down.x, p1_flip_2d.down.y]; [p2_flip_2d.up.x, p2_flip_2d.up.y]; [p2_flip_2d.middle.x, p2_flip_2d.middle.y];...
            [p2_flip_2d.down.x, p2_flip_2d.down.y]];
        skel_points_3d_flip = [skel_points_3d_flip; [p1_flip_3d.up.x, p1_flip_3d.up.y, p1_flip_3d.up.z]; [p1_flip_3d.middle.x, p1_flip_3d.middle.y, p1_flip_3d.middle.z];...
            [p1_flip_3d.down.x, p1_flip_3d.down.y, p1_flip_3d.down.z]; [p2_flip_3d.up.x, p2_flip_3d.up.y, p2_flip_3d.up.z]; [p2_flip_3d.middle.x, p2_flip_3d.middle.y, p2_flip_3d.middle.z];...
            [p2_flip_3d.down.x, p2_flip_3d.down.y, p2_flip_3d.down.z]];
        %% Write points to file
        write2file(f1,skel_points_2d);
        write2file(f2,skel_points_3d);
        write2file(f3,skel_points_2d_flip);
        write2file(f4,skel_points_3d_flip);
    end
    fclose(f1);
    fclose(f2);
    fclose(f3);
    fclose(f4);
end