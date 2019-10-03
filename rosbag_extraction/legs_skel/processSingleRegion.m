function [p1,p2,skel] = processSingleRegion(labelMask,region,area_thresh)

%% Try split region
labelMaskFinal = zeros(size(labelMask));
labelMaskFinal(labelMask==region) = 1;
labelMaskFinal=imfill(labelMaskFinal,'holes');
se = strel('square',7);
BW=imopen(labelMaskFinal,se);
[labelMask2,numberOfRegions2] = bwlabel(BW,8);
%coloredLabelSkinImage2 = label2rgb(labelSkinMask2,'hsv','black','shuffle');
%imshow(coloredLabelSkinImage2)
b = regionprops(labelMask2,'Area');
[~,region2] = find([b.Area]>area_thresh(1) & [b.Area]<area_thresh(2));
%% Check new regions
if (length(region2)==1)
    labelMaskFinal = zeros(size(labelMask2));
    labelMaskFinal(labelMask2==region2) = 1;
    se = strel('disk',15);
    labelMaskFinal=imdilate(labelMaskFinal,se);
    skel = bwmorph(labelMaskFinal,'skel',Inf);
    stats = regionprops(skel, 'BoundingBox');
    box1 = round([stats.BoundingBox(1),stats.BoundingBox(2),...
        round(stats.BoundingBox(3)/2),stats.BoundingBox(4)]);
    box2 = round([stats.BoundingBox(1)+round(stats.BoundingBox(3)/2),stats.BoundingBox(2),...
        round(stats.BoundingBox(3)/2),stats.BoundingBox(4)]);
    %process skeleton leg1
    skel_box1 = skel;
    skel_box1(box2(2):min(box2(2)+box2(4),size(skel,1)),box2(1):min(box2(1)+box2(3),size(skel,2)))=0;
    p1 = findSkelPoints(skel_box1);
    %process skeleton leg2
    skel_box2 = skel;
    skel_box2(box1(2):min(box1(2)+box1(4),size(skel,1)),box1(1):min(box1(1)+box1(3),size(skel,2)))=0;
    p2 = findSkelPoints(skel_box2);
    skel = max(skel_box1,skel_box2);
elseif length(region2)==2
    [p1,p2,skel] = processDoubleRegions(labelMask2,region2);
elseif length(region2)>2
    [p1,p2,skel] = processNoRegions(labelMask2);
elseif isempty(region2)
    [p1,p2,skel] = processNoRegions(labelMask2);
end
end