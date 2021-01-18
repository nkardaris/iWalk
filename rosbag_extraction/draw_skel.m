clear; clc;
close all;

k2d = importdata('/media/rmt1/iwalk/pose3d/validation_2020-06-29-10-48-44_cameraback_audio_compr.csv');


SkeletonConnectionMap = [ [0 1];  
                          [1 2]; 
                          [2 3]; 
                          [3 4];
                          [1 5];
                          [5 6];  
                          [6 7];
                          [1 8]; 
                          [8 9];
                          [9 10];
                          [10 11];  
                          [8 12];
                          [12 13];  
                          [13 14];
                          [0 15];
                          [0 16];
                          [15 17];
                          [16 18];
                          [14 19];  
                          [19 20];
                          [14 21];
                          [11 22];
                          [22 23];
                          [11 24];
                        ] + 1;

writerObj = VideoWriter('~/Desktop/myVideo_p1.avi');
writerObj.FrameRate = 30;
open(writerObj);

for k=1:length(floor(k2d/2))
  if mod(k,1000)==0
      k
  end
  a=k2d(k,:);
  b=reshape(a,3,25); 
  for i=1:14
      X1 = -[b(1,SkeletonConnectionMap(i,1)) b(1,SkeletonConnectionMap(i,2))];
      Y1 = -[b(2,SkeletonConnectionMap(i,1)) b(2,SkeletonConnectionMap(i,2))];
      Z1 = [b(3,SkeletonConnectionMap(i,1)) b(3,SkeletonConnectionMap(i,2))];
      line(Z1,X1,Y1, 'LineWidth', 3.5, 'LineStyle', '-', 'Marker', '+', 'Color', 'r', 'MarkerSize', 5);
      %plot3(b(3,i),b(1,i),-b(2,i),'*');
      hold on;
  end
  axis equal;
  xlim([302,2000])
  ylim([-1200 1200])
  zlim([-1200 2000])
  %set(gca,'xtick',[]);
  %set(gca,'ytick',[]);
  %set(gca,'ztick',[]);
  set(gca, 'CameraPosition', [-3471.039 -3426.736 2116.416]);
  %set(gca, 'CameraPosition', [-19147.7171 -127.6668 60.8854]);
  set(gca,'FontSize',20)
  %pause(0.07);
  F = getframe(gcf);
  F.cdata = imresize(F.cdata,[848,480]);
  writeVideo(writerObj, F);
  clf('reset')
end

close(writerObj);
