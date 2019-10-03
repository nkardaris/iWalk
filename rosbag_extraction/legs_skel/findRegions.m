function [labelMask,region] = findRegions(img2,area_thresh)

se = strel('disk',4);
img3=imerode(img2,se);
[labelMask,numberOfRegions] = bwlabel(img3,8);
%coloredLabelSkinImage = label2rgb(labelSkinMask,'hsv','black','shuffle');
%imshow(coloredLabelSkinImage);
a = regionprops(labelMask,'Area');
[~,region] = find([a.Area]>area_thresh(1) & [a.Area]<area_thresh(2));