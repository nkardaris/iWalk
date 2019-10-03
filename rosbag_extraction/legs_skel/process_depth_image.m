function [img2,depth_size] = process_depth_image(depth1,minmax,box_crop,thresh_1,thresh_2)

depth1 = imrotate(depth1,90);
depth1=im2double(depth1);
depth1=round((depth1.*minmax.depth_max)+minmax.depth_min);
depth_size = size(depth1);
img=imcrop(depth1,[box_crop.crop_x,box_crop.crop_y,box_crop.len_x,box_crop.len_y]);
%img = flipdim(img ,2);
img2 = zeros(size(img));
img2(img>thresh_1 & img<thresh_2) = img(img>thresh_1 & img<thresh_2);
