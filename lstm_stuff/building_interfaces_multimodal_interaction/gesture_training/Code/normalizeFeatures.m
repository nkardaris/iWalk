% Feature Vector Normalization: three options: global(peak-to-peak), local, semantic 

% Giorgos Evangelopoulos, CVSP, NTUA

function featureVectorN = normalizeFeatures(featureVector,normSizeMethod,structVector,start_frame,end_frame,normSize,normMethod)

if nargin<7, normMethod = 'var'; end;
if nargin<6, normSize = 128; end;
if nargin<5, end_frame = size(featureVector,1); end;
if nargin<4, normSize = 1; end;
if (nargin==2)&& strcmp(normSizeMethod,'struct'), normSizeMethod = 'global'; end;
if nargin<2, normSizeMethod = 'global'; end;

featureVectorN = zeros(size(featureVector));

switch normSizeMethod
    
    case 'struct'
             
        % in case start_frame is not 1
        structVectorMod = structVector-start_frame+1;
        structIn = find(structVectorMod(:,1)<=1);
        structFrames = structVectorMod(structIn(end):end,:);
        structFrames(1,1) = 1;
        
        % in case end_frame is not length(featureVector)
        end_frame = min(length(featureVector),end_frame); 
        structIn = find(structFrames(:,2)<end_frame);
        structEnd = min(structIn(end)+1,length(structFrames));
        structFrames = structFrames(1:structEnd,:);
        structFrames(end,end) = end_frame;
        
        for i = 1:length(structFrames)
            data = clust_normalize(featureVector(structFrames(i,1):structFrames(i,2),:),normMethod);
            featureVectorN(structFrames(i,1):structFrames(i,2),:) = data.X; clear data;
        end;
    
    case 'global'
        
        data = clust_normalize(featureVector,normMethod); featureVectorN = data.X; clear data;
        featureVectorN(isnan(featureVectorN)) = 0;
        

        
    otherwise %case 'local
        
        nFramesTotal  = size(featureVector,1);
        nChunks = floor((nFramesTotal-normSize)./normSize)+1;  % number of chunks in total frame length
    
        for iChunk = 1:nChunks
            current_start_frame = (iChunk-1)*normSize + 1;
            current_end_frame = current_start_frame+normSize-1;
            
            data = clust_normalize(featureVector(current_start_frame:current_end_frame,:),normMethod);
            featureVectorN(current_start_frame:current_end_frame,:) = data.X; clear data;
        end;
        
end;