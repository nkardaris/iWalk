function [p1,p2,skel] = processNoRegions(labelMask)

p1.middle.x = NaN;
p1.middle.y = NaN;
p1.up.x = NaN;
p1.up.y = NaN;
p1.down.x = NaN;
p1.down.y = NaN;

p2.middle.x = NaN;
p2.middle.y = NaN;
p2.up.x = NaN;
p2.up.y = NaN;
p2.down.x = NaN;
p2.down.y = NaN;

skel = zeros(size(labelMask));