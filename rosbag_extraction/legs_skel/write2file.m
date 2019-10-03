function write2file(f,points)

for i=1:size(points,1)
    for j=1:size(points,2)
        fprintf(f,'%f',points(i,j));
        if (i==size(points,1)) && (j==size(points,2))
            fprintf(f,'\n');
        else
            fprintf(f,',');
        end
    end
end
        