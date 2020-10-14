#!/usr/bin/env python
import os
import rosbag
import sys
from std_msgs.msg import Int32, String
import matlab_wrapper as mw
import numpy as np
import pickle

thebag=sys.argv[1]
audio_topic=sys.argv[2]
outfile=sys.argv[3]
srt=sys.argv[4]

nChannels = 1
rate = 48000

d = os.path.dirname(sys.argv[0]) 

#ml = mw.MatlabSession(matlab_root = '/usr/local/MATLAB/R2016a')
ml = mw.MatlabSession()
          
bag = rosbag.Bag(thebag ,'r')
print "opening rosbag file..."
f = open(outfile + '.raw','wb')
print "writing meassages to file..."
timestampsnsec = []
data = []
for topic,msg,t in bag.read_messages(topics = [audio_topic]):
    #print msg.data
    #frame = np.fromstring(msg.data, dtype=np.int32)
    #print frame.shape
    #f.write(msg.data)
    data.append(msg.data)
    timestampsnsec.append(float(t.to_nsec())/1000000)

bag.close()

print "extract segments according to the given srt..."
with open(srt, "r") as anot_file:
    annotations = [line.strip('\n') for line in open(srt, "r").readlines()]
    annotations = [line.split(" ") for line in annotations if line]
    start_times = [float(annotations[i][0])/1000000 for i in xrange(len(annotations))]
    end_times = [float(annotations[i][1])/1000000 for i in xrange(len(annotations))]
print start_times[0],end_times[-1]

startframe = min(enumerate(timestampsnsec), key=lambda x: abs(x[1]-float(start_times[0])))
endframe = min(enumerate(timestampsnsec), key=lambda x: abs(x[1]-float(end_times[-1])))
print startframe[0], endframe[0]
#frames = [min(enumerate(timestampsnsec), key=lambda x: abs(x[1] - t))[0] for t in np.arange(float(start_times[0]),float(end_times[-1]),40.0).tolist()]
begin_frame = 0
frames = []
for t in np.arange(float(start_times[0]),float(end_times[-1]),1200).tolist():
   min_tmp = float('Inf')
   for x in range(begin_frame, len(timestampsnsec)):
       dist_tmp = abs(timestampsnsec[x] - t)
       if (dist_tmp < min_tmp):
           min_tmp = dist_tmp
           begin_frame = x
       if (dist_tmp > min_tmp) and (min_tmp < float('Inf')):
           frames.append(begin_frame)
           break
print len(frames)
frames_diff = np.diff(frames)
frames_diff = np.insert(frames_diff,0,12)
print 'Save diff frames'
with open('frames.txt', "w") as frame_file:
   for fi in frames_diff:
   #for fi in np.arange(float(fields[0]),float(fields[1]),10).tolist():
       frame_file.write("%f\n" % fi)
##
#sys.exit()
#for msg in data[startframe[0]:endframe[0]]:
#    f.write(msg)
#f.close()
print 'Save data'
frame_counter = 0
msg = [0,0,0,0,0,0,0,0,0,0,0,0]
for i in xrange(len(frames_diff)):
   #print frames_diff[i]
   if (frames_diff[i]>0):
       for j in range(frames_diff[i]):
           #print j
           del msg[0]
           #print msg
           try:
                msg.append(data[startframe[0]+frame_counter])
                frame_counter += 1
           except:
                print "Caught it!"
                continue
   #print len(msg)
   for msg_tmp in msg:
       f.write(msg_tmp)
f.close()
   
   

#sys.exit()


ml.put('outfile', outfile)
ml.put('nChannels', nChannels)
ml.put('rate', rate)
ml.put('d', d)
print "converting raw to wav..."
ml.eval('addpath(d)')
ml.eval('raw2wav(outfile,nChannels,rate)')
print "DONE"

#timestampsnsec.sort(key=type(timestampsnsec[0]))
#print 'First time stamp: %f\n' % (timestampsnsec[0])
