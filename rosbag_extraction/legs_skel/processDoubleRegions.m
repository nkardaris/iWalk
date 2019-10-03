function [p1,p2,skel] = processDoubleRegions(labelMask,region)

%process skeleton leg1
labelMaskFinal1 = zeros(size(labelMask));
labelMaskFinal1(labelMask==region(1)) = 1;
se = strel('disk',15);
labelMaskFinal1=imdilate(labelMaskFinal1,se);
skel_box1 = bwmorph(labelMaskFinal1,'skel',Inf);
p1 = findSkelPoints(skel_box1);
%process skeleton leg2
labelMaskFinal2 = zeros(size(labelMask));
labelMaskFinal2(labelMask==region(2)) = 1;
se = strel('disk',15);
labelMaskFinal2=imdilate(labelMaskFinal2,se);
skel_box2 = bwmorph(labelMaskFinal2,'skel',Inf);
p2 = findSkelPoints(skel_box2);
skel = max(skel_box1,skel_box2);