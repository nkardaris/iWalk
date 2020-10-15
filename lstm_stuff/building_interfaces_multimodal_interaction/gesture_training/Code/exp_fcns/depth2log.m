function depth2log(path1,path2)

%path1 = './2016-07-26-11-28-11-athena-exp2_AudioGest_legs_depth/';
%path2 = './2016-07-26-11-28-11-athena-exp2_AudioGest_legs_depth_medlog/';
mkdir(path2);

window = 5;
use_median = 0;
use_morph = 0;
I_buf=[];
files_num = length(dir([path1 '/image*.png']));
files_num_out = length(dir([path2 '/image*.png']));
index = floor(window/2);

if (files_num_out~=files_num)
%check if conversion has done

for i=0:(files_num-1)
    %depth to log
    I=double(rgb2gray(imread(sprintf('%s/image%06d.png',path1,i))));
    I1=log(I);
    I2 = I1;
    I2(I1==-Inf)=0;
    %I2(I1==-Inf)=+Inf;
    %min1 = min(I2(:));
    %I2(I2==+Inf)=min1;
    I2=mat2gray(I2);
    %use temporal median smoothing
    if use_median
        if (i+1<window)
            I_buf = cat(3,I_buf,I2);
            if (i<index)
                I_med = I2;
                I3(:,:,1) = I_med;
                I3(:,:,2) = I_med;
                I3(:,:,3) = I_med;
                imwrite(I3,sprintf('%s/image%06d.png',path2,i));
            end
        else
            I_buf = cat(3,I_buf,I2);
            I_med11 = mat2gray(median(I_buf,3));
            I_med1 = I_buf(:,:,3);
            I_med1(I_med1==0) = I_med11(I_med1==0);
            I_med = I_med1;
            %use morphological smoothing
            if use_morph
                B = strel('disk',2);
                I_med2 = imopen(I_med1,B);
                I_med(I_med1>=0.8*max(I_med1(:))) = I_med2(I_med1>=0.8*max(I_med1(:)));
            end
            I_med = mat2gray(I_med);
            I_buf(:,:,1) = [];
            I3(:,:,1) = I_med;
            I3(:,:,2) = I_med;
            I3(:,:,3) = I_med;
            imwrite(I3,sprintf('%s/image%06d.png',path2,index));
            index = index+1;
        end
    else
        I3(:,:,1) = I2;
        I3(:,:,2) = I2;
        I3(:,:,3) = I2;
        imwrite(I3,sprintf('%s/image%06d.png',path2,i));
    end  
end

if use_median
    for i=index:files_num-1
        I=double(rgb2gray(imread(sprintf('%s/image%06d.png',path1,i))));
        I1=log(I);
        I2 = I1;
        I2(I1==-Inf)=+Inf;
        min1 = min(I2(:));
        I2(I2==+Inf)=min1;
        I2=mat2gray(I2);
        I3(:,:,1) = I2;
        I3(:,:,2) = I2;
        I3(:,:,3) = I2;
        imwrite(I3,sprintf('%s/image%06d.png',path2,i));
    end
end

end
        
