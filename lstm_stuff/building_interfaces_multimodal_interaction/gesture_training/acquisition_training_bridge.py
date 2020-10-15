import sys
import os
import code
import re
import yaml
import datetime
import csv
import shutil

def main(args):
    # Load configuration files
    if len(args) < 5:
        print("\nPlease specify input/output dirs and file lists")
        print("Usage: training main [acquisition_path] [annotation_path] [exper_type] [bag_list]\n")
        return
    else:
        path_acquisition = str(args[1])
        bag_list_file = str(args[4])
        path_annotations = str(args[2])
        exper_type = str(args[3])
        reg_expr = "(.*)"+ exper_type + ".bag"
        
        print path_acquisition, path_annotations, bag_list_file, reg_expr
        
	files = os.listdir(path_acquisition)
        basenames = [re.search(reg_expr, f).group(1) for f in files if re.search(reg_expr, f)]
        bagfiles = [b + exper_type + ".bag" for b in basenames]
        annotation_files = [b + exper_type + ".srt" for b in basenames]
        logfiles = [b + exper_type + ".csv" for b in basenames]
        print bagfiles, annotation_files
        for b in xrange(len(basenames)):
            if not os.path.isfile(os.path.join(path_annotations,annotation_files[b])):
                error_string = "Annotations %s does not exist" % annotation_files[b]
                raise OSError(error_string)
            elif not os.path.isfile(os.path.join(path_annotations,logfiles[b])):
                error_string ="Logfile %s does not exist" % logfiles[b] 
                raise OSError(error_string)
        
        if os.path.isfile(bag_list_file):
            f = open(bag_list_file, "a")
        else:
            f = open(bag_list_file, "w")
        
        for b in xrange(len(bagfiles)):
            lines = [l for l in csv.reader(open(os.path.join(path_annotations, logfiles[b])))]
            params = {lines[0][i]: lines[1][i] for i in xrange(len(lines[0]))}            
            f.write("%s %s %s\n" % (params['Patient'], os.path.join(path_acquisition,bagfiles[b]), os.path.join(path_annotations,annotation_files[b])) )
        
        f.close()
            

if __name__ == '__main__':
    main(sys.argv)

