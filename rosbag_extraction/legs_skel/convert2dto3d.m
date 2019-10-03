function [p_3d,p_2d] = convert2dto3d(p_2d,depth,crop_x,crop_y)

fy = 323.5665;
fx = 323.5665;
cy = 318.3844;
cx = 183.7796;
win_minus = 3;
win_plus = win_minus;

if isnan(p_2d.x)
    p_2d.x = NaN;
    p_2d.y = NaN;
    p_3d.x = NaN;
    p_3d.y = NaN;
    p_3d.z = NaN;
    return;
end

depth_buf = depth(max(1,(p_2d.y-win_minus)):min((p_2d.y+win_plus),size(depth,1)),...
    max(1,(p_2d.x-win_minus)):min((p_2d.x+win_plus),size(depth,2)));

p_3d.z = round(median(depth_buf(depth_buf~=0)));
p_2d.x = p_2d.x+crop_x;
p_2d.y = p_2d.y+crop_y;

if ~isnan(p_3d.z)
    p_3d.x = (p_2d.x-cx)*p_3d.z/fx;
    p_3d.y = (p_2d.y-cy)*p_3d.z/fy;
else
    p_3d.x = NaN;
    p_3d.y = NaN;
end