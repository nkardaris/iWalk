% SIMPLE_DELTAS   Delta computation for recognition (from BLASR)
% 		  with no reordering or scaling (only c, no e!) 
%
%  feat = simple_deltas(c); 
%
%  processes the raw features (delta,ddelta computation, 
%  energy normalization, NO shuffling of features) according
%  to BLASR. The output is BLASR-like feature set...

% Alexandros Potamianos, AT&T Shannon Labs, Sept 1998
% AGP, TUC, Mar 2012

%  -0.7488, -0.3744, 0, 0.3744, 0.7488
%  -0.375, 0, 0.375

function feat = simple_deltas(c)

filt1 = [-0.7488, -0.3744, 0, 0.3744, 0.7488];
filt2 = [-0.375, 0, 0.375];

C = size(c,1);
L = size(c,2);

if 1%(C > L)
  c = c';
  [C,L] = size(c);
  rever = 1;
else 
  rever = 0;
end

dc = zeros(C,L);
ddc = zeros(C,L);

for i = 3:L-2
  for j = 1:C
    dc(j,i) = sum(filt1.*c(j,i-2:i+2)); 
  end
end

for i = 4:L-3
  for j = 1:C
    ddc(j,i) = sum(filt2.*dc(j,i-1:i+1)); 
 end
end

%feat = [c;dc;ddc];
feat = [c;dc];

if (rever == 1)
  feat = feat';
end


