function [p_3d,p_2d] = flip_points(p_3d,p_2d,depth_size)

fy = 323.5665;
fx = 323.5665;
cy = 318.3844;
cx = 183.7796;

if isnan(p_2d.x)
    return
end
%crop_x = depth_size(2)-(crop_x+len_x);

p_2d.x = depth_size(2)-p_2d.x;
p_3d.x = (p_2d.x-cx)*p_3d.z/fx;