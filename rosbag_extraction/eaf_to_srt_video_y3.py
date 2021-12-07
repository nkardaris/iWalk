from lxml import etree
import sys
import math
import cv2
import os


full_list_file = '/home/nikos/code/iWalk/rosbag_extraction/full_list_y3'
fps = 30


full_list = []
with open(full_list_file) as file_list:
    for line in file_list.readlines():
        elements = line.strip('\n').split(' ')
        if len(elements) > 2:
            full_list.append({'subject': elements[0], 'video_file': elements[1], 'eaf': elements[2], 'srt': elements[3]})
            print(full_list[-1])
            if not os.path.exists(full_list[-1]['eaf']) or not os.path.exists(full_list[-1]['video_file']):
                print("There is a problem here)")


for video in full_list:
    xml = video['eaf']
    video_file = video['video_file']
    srt_file = video['srt']

    cap = cv2.VideoCapture(video_file)
    vid_length = int(cap.get(cv2.cv.CV_CAP_PROP_FRAME_COUNT))
    fps2 = int(cap.get(cv2.cv.CV_CAP_PROP_FPS))  # OpenCV < 3
    # fps2 = int(cap.get(cv2.CAP_PROP_FPS)) # OpenCV >= 3
    if vid_length == 0:
        sys.exit()
    print "Video length: ", vid_length
    cap.release()

    actions_dict = ['Sitted', 'StandUpPrep', 'StandUp', 'SitDown', 'Walking', 'StandingStill', 'HandCross',
                'HandCrossTurn', 'HandOpenTurn', 'HandOpen', 'WeightMoves', 'StepsHigh', 'TurnStanding', 'Gesture',
                'ComeCloser', 'WantStandUp', 'WantSitDown', 'Halt']

    # action_dict = {'HandOpenBreath': 'HandOpenSitted', 'ComeCloserNoVoice': 'ComeCloser',
    #                'WantStandUpNoVoice': 'WantStandUp', 'WantSitDownNoVoice': 'WantSitDown',
    #                'StopNoVoice': 'Stop', 'EndNoVoice': 'End'}

    # reject_list = {'BreastProj', 'ComeCloserNoSeen', 'WantStandUpNoSeen', 'WantSitDownNoSeen', 'StopNoSeen', 'EndNoSeen'}

    #reject_list = {'WeightMoves', 'Gesture', 'ComeCloser', 'WantStandUp', 'WantSitDown', 'Stop', 'End'}
    reject_list = {}

    time_slots = {}

    tree = etree.parse(xml)

    for child in tree.iter():
        if child.tag == "TIME_SLOT":
            time_slots[child.attrib['TIME_SLOT_ID']] = int(child.attrib['TIME_VALUE'])
        if child.tag == "TIER":
            if child.attrib['TIER_ID'] == 'action_gesture':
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
            if annotation_value not in actions_dict:
                print("*** file %s: %s not in action dict" % (xml, annotation_value))
                continue
            # if annotation_value in action_dict:
            #     annotation_value = action_dict[annotation_value]
            # print time_start, time_end, annotation_value
            if annotation_value is not None:
                file.write("%d %d %s\n" % (frame_start, frame_end, annotation_value.encode("utf-8").strip()))
