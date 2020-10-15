from lxml import etree
import sys
import math
import cv2

xml = sys.argv[1]
video = sys.argv[2]
srt_file = sys.argv[3]
fps = int(sys.argv[4])

cap = cv2.VideoCapture(video)
vid_length = int(cap.get(cv2.cv.CV_CAP_PROP_FRAME_COUNT))
if vid_length == 0:
    sys.exit()
print "Video length: ", vid_length

action_dict = {'HandOpenBreath': 'HandOpenSitted', 'ComeCloserNoVoice': 'ComeCloser',
               'WantStandUpNoVoice': 'WantStandUp', 'WantSitDownNoVoice': 'WantSitDown',
               'StopNoVoice': 'Stop', 'EndNoVoice': 'End'}

reject_list = {'BreastProj', 'ComeCloserNoSeen', 'WantStandUpNoSeen', 'WantSitDownNoSeen', 'StopNoSeen', 'EndNoSeen'}

time_slots = {}

tree = etree.parse(xml)

for child in tree.iter():
    if child.tag == "TIME_SLOT":
        time_slots[child.attrib['TIME_SLOT_ID']] = int(child.attrib['TIME_VALUE'])
    if child.tag == "TIER":
        if child.attrib['TIER_ID'] == 'action':
            file = open(srt_file, "w")
    if child.tag == "ANNOTATION":
        alignable_annotation = child.getchildren()[0]
        time_start = time_slots[alignable_annotation.attrib['TIME_SLOT_REF1']]
        time_end = time_slots[alignable_annotation.attrib['TIME_SLOT_REF2']]
        frame_start = max(min(math.ceil(time_start * (fps / 1000.0)), vid_length), 1)
        frame_end = min(math.floor(time_end * (fps / 1000.0)), vid_length)
        annotation_value = alignable_annotation.getchildren()[0].text
        if annotation_value in reject_list:
            continue
        if annotation_value in action_dict:
            annotation_value = action_dict[annotation_value]
        # print time_start, time_end, annotation_value
        if annotation_value is not None:
            file.write("%d %d %s\n" % (frame_start, frame_end, annotation_value.encode("utf-8").strip()))
