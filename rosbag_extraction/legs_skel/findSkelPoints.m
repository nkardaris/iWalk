function p = findSkelPoints(skel)

skel_centroid = regionprops(skel,'Centroid');
p.middle.x = round(skel_centroid(1).Centroid(1));
p.middle.y = round(skel_centroid(1).Centroid(2));
B = bwmorph(skel, 'branchpoints');
[y1,x1] = find(B==1);
if ~isempty(y1)
    [min_y1,idx_min] = min(y1);
    [max_y1,idx_max] = max(y1);
    p.up.x = x1(idx_min);
    p.up.y = y1(idx_min);
    p.down.x = x1(idx_max);
    p.down.y = y1(idx_max);
else
    p.middle.x = NaN;
    p.middle.y = NaN;
    p.up.x = NaN;
    p.up.y = NaN;
    p.down.x = NaN;
    p.down.y = NaN;
end
