close all
clear

writerObj = VideoWriter('~/Desktop/myVideo_normal7_stepslow_3d.avi');
writerObj.FrameRate = 60;
open(writerObj);

%depth_path = '/Users/pkoutras/Desktop/';
depth_path = '/Users/pkoutras/Desktop/2019-08-29-16-55-57-norm6-bath';
aa = dir(fullfile(depth_path,'/camera3_depth', '*.png'));
bb=dir(fullfile(depth_path,'/camera3_depth', '*.mat'));
%% Parameters
box_crop.crop_x = 50;
box_crop.crop_y = 200;
box_crop.len_x = 250;
box_crop.len_y = 270;
thresh_1=300;
thresh_2=1500;
%% iterate over frames
for ii=1027:1459  %1027:1459%25909:26104%24453 24591
    tic;
    display(strcat('time-frame: ', num2str(ii)))
    skel_points_3d{ii} = [];
    skel_points_2d{ii} = [];
    skel_points_3d_flip{ii} = [];
    skel_points_2d_flip{ii} = [];
    %% Pre-process Depth
    depth1=imread(fullfile(depth_path,'/camera3_depth',aa(ii).name));
    minmax=load(fullfile(depth_path,'/camera3_depth',bb(ii).name));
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
    skel_points_2d{ii} = [skel_points_2d{ii}; [p1_2d.up.x, p1_2d.up.y]; [p1_2d.middle.x, p1_2d.middle.y];...
        [p1_2d.down.x, p1_2d.down.y]; [p2_2d.up.x, p2_2d.up.y]; [p2_2d.middle.x, p2_2d.middle.y];...
        [p2_2d.down.x, p2_2d.down.y]];
    skel_points_3d{ii} = [skel_points_3d{ii}; [p1_3d.up.x, p1_3d.up.y, p1_3d.up.z]; [p1_3d.middle.x, p1_3d.middle.y, p1_3d.middle.z];...
        [p1_3d.down.x, p1_3d.down.y, p1_3d.down.z]; [p2_3d.up.x, p2_3d.up.y, p2_3d.up.z]; [p2_3d.middle.x, p2_3d.middle.y, p2_3d.middle.z];...
        [p2_3d.down.x, p2_3d.down.y, p2_3d.down.z]];
    % Flipped
    skel_points_2d_flip{ii} = [skel_points_2d_flip{ii}; [p1_flip_2d.up.x, p1_flip_2d.up.y]; [p1_flip_2d.middle.x, p1_flip_2d.middle.y];...
        [p1_flip_2d.down.x, p1_flip_2d.down.y]; [p2_flip_2d.up.x, p2_flip_2d.up.y]; [p2_flip_2d.middle.x, p2_flip_2d.middle.y];...
        [p2_flip_2d.down.x, p2_flip_2d.down.y]];
    skel_points_3d_flip{ii} = [skel_points_3d_flip{ii}; [p1_flip_3d.up.x, p1_flip_3d.up.y, p1_flip_3d.up.z]; [p1_flip_3d.middle.x, p1_flip_3d.middle.y, p1_flip_3d.middle.z];...
        [p1_flip_3d.down.x, p1_flip_3d.down.y, p1_flip_3d.down.z]; [p2_flip_3d.up.x, p2_flip_3d.up.y, p2_flip_3d.up.z]; [p2_flip_3d.middle.x, p2_flip_3d.middle.y, p2_flip_3d.middle.z];...
        [p2_flip_3d.down.x, p2_flip_3d.down.y, p2_flip_3d.down.z]];
    toc;
    %% Draw points
    if 1
    figure(1);
    imshow(skel);
    hold on;
    plot([p1_2d.up.x,p1_2d.middle.x,p1_2d.down.x]-box_crop.crop_x,[p1_2d.up.y,p1_2d.middle.y,p1_2d.down.y]-box_crop.crop_y,'b')
    plot([p2_2d.up.x,p2_2d.middle.x,p2_2d.down.x]-box_crop.crop_x,[p2_2d.up.y,p2_2d.middle.y,p2_2d.down.y]-box_crop.crop_y,'r')
    hold off;
    pause(0.05);
    end
    if 1
    figure(2);
    %plot3([p1_3d.up.z,p1_3d.middle.z,p1_3d.down.z],-[p1_3d.up.x,p1_3d.middle.x,p1_3d.down.x],-[p1_3d.up.y,p1_3d.middle.y,p1_3d.down.y],'b');
    plot3(p1_3d.middle.z,-p1_3d.middle.x,-p1_3d.middle.y,'bx','Markersize',20)
    hold on;
    %plot3([p2_3d.up.z,p2_3d.middle.z,p2_3d.down.z],-[p2_3d.up.x,p2_3d.middle.x,p2_3d.down.x],-[p2_3d.up.y,p2_3d.middle.y,p2_3d.down.y],'r');
    plot3(p2_3d.middle.z,-p2_3d.middle.x,-p2_3d.middle.y,'rx','Markersize',20)
    axis equal;
    xlim([thresh_1,thresh_2-500])
    ylim([-300 100])
    zlim([-300 1000])
    %set(gca, 'CameraPosition', [-5018.8693 , -102.7054, 437.51046]);
    set(gca, 'CameraPosition', [-2864.6718, -1421.5003, 762.74568]);
    %set(gca, 'CameraPosition', [650, -100, 4793.4165]);
    xlabel('Z');
    ylabel('X');
    zlabel('Y');
    F = getframe(gcf);
    F.cdata = imresize(F.cdata,[360,640]);
    writeVideo(writerObj, F);
    clf('reset')
    end
end

close(writerObj)