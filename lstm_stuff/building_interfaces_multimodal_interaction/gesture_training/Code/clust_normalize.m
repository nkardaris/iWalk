function data = clust_normalize(data,method)

%   method     description
%   'var'      Variance is normalized to one (linear operation).
%   'range'    Values are normalized between [0,1] (linear operation).


if nargin==1, method ='range'; end;

if (~isstruct(data))||(any(strcmp(fieldnames(data),'X')))
    dataX = data; clear data;
    data.X = dataX; clear dataX;
end;

data.Xold = data.X;

if strcmp(method,'range')
     data.min=min(data.X);
     data.max=max(data.X);
     %data.X = data.X / data.max;
     data.X=(data.X-repmat(min(data.X),size(data.X,1),1))./(repmat(max(data.X),...
         size(data.X,1),1)-repmat(min(data.X),size(data.X,1),1) + eps); %added the eps here!!!
 elseif strcmp(method,'var')
     data.mean=mean(data.X);
     data.std=std(data.X);
     data.X=(data.X-repmat(mean(data.X),size(data.X,1),1))./(repmat(std(data.X),size(data.X,1),1));
     if sum(isnan(data.std))>0 || sum(isnan(data.mean))>0 || sum(isinf(data.std))>0 || sum(isinf(data.mean))>0
         aaa=1;
     end
 else
     error('Unknown method given')
end
