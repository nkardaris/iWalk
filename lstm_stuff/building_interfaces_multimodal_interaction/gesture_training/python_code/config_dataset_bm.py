#!/usr/share/python3

# Imports

import os
import yaml
import munch

import numpy as np

# Functions

def dead_spaces(clips):
    """
    Function to return dead space clips between a sequence of clips.
    """
    anti_frame_seq = []
    frame_seq = []
    for c in clips:
        frame_rng = (int(c['startFrame']), int(c['endFrame']))
        frame_seq.append(frame_rng)

    # drop the frames before the first/after the last clips as setup frames/irrelevant
    for i in range(1, len(frame_seq)):
        anti_rng = (frame_seq[i-1][1]+1, frame_seq[i][0]-1) # inclusive bounds
        anti_frame_seq.append(anti_rng)

    # construct clip structures for all the above
    clips = []
    for af in anti_frame_seq:
        clips.append(munch.Munch.fromDict({ \
                'subject_id': -1, 'subject_name': '', 'rosbag': '', \
                'class_label': '', 'iteration': -1}))
        clips[-1].subject_id = subject
        clips[-1].subject_name = subject_names[subject]
        clips[-1].rosbag = rosbag
        clips[-1].frames = os.path.join( \
                params.extracted_frames_path, \
                rosbag_basename, \
                '{:08d}.png')

        # -1 due to indexing style starting from 0 for Python
        clips[-1].startFrame = float(a[0])-1
        clips[-1].endFrame = float(a[1])-1

        if (bm and actions[nact] == 'bm'):
            clips[-1].class_label = 'bm'
            clips[-1].iteration = iter_cnt_full[subject, nact_real]
        else:
            clips[-1].class_label = a[2]
            clips[-1].iteration = iter_cnt[subject, nact]

        clips[-1].class_label = nact
        clips[-1].name = '{}_{}_{}' \
            .format(clips[-1].subject_name, \
            a[2], clips[-1].iteration)


def set_diff(l1, l2):
    """
    Computes the set difference of two lists. The output will contain
    elements that exist in l1 but do not exist in l2.
    """
    s2 = set(l2)
    return [e for e in l1 if e not in s2]


def idx_sl(struct_list, attribute, value, negate=False):
    """
    A "struct" list search utility. Input is a list of Munches,
    an attribute that is searched and a target value to be found.
    Returns all indices where value is found. If negate is True,
    returns all indices where value is NOT found instead.
    """
    tars = [getattr(elem, attribute) for elem in struct_list]
    
    if (not negate):
        return [i for i in range(len(tars)) if tars[i] == value]
    else:
        return [i for i in range(len(tars)) if tars[i] != value]


def config_dataset_bm(params):
    """
    This function is responsible for general housekeeping of the
    datasets. The idea is to generate splits in the cross-validation
    sense for ML models.
    """

    # Read data from parameters
    actions_full = params.vocabulary_full
    subject_names = params.subjects
    subject_ids = list(range(len(subject_names)))
    actions = params.vocabulary

    # Set up background
    if (hasattr(params, 'background_model') and \
            params.background_model):
        bm = True
        actions.append('bm')
        background_actions = set_diff(actions_full, actions)

        print('--- BM ---')
        print(background_actions)
        if (hasattr(params, 'exclude_bm')):
            background_actions = set_diff( \
                    background_actions, params.exclude_bm)
    else:
        bm = False

    # Set up rosbags
    rosbags_list = params.files_list
    rosbags = []
    with open(rosbags_list, 'r') as frl:
        raw_data = [line.strip().split() for line in frl]
        for l in raw_data:
            rosbags.append(munch.Munch.fromDict({ \
                    'subject_name': l[0], \
                    'file': l[1], \
                    'annotation_file': l[2]}))
    
    # A few numbers
    n_classes = len(actions)
    n_subjects = len(subject_names)
    n_vids = len(rosbags)
    
    # Set up clips structures
    clips = []

    # Set up counters
    iter_cnt = np.zeros((n_subjects, len(actions)))
    iter_cnt_full = np.zeros((n_subjects, len(actions_full)))

    # Loop over all videos
    for v in range(n_vids):

        # Skip if the subject is unknown
        if (rosbags[v].subject_name not in subject_names):
            continue

        # Find the rosbag
        rosbag = rosbags[v].file # extract the file path
        _, rosbag_filename = os.path.split(rosbag)
        rosbag_basename, _ = os.path.splitext(rosbag_filename)
        subject = subject_ids[subject_names \
                .index(rosbags[v].subject_name)]
    
        # Read annotations file
        annotation = []
        with open(rosbags[v].annotation_file, 'r') as fid:
            annotation = [line.strip().split() for line in fid]

        # If the number of clips is limited, enforce it randomly
	# TODO is sorting required here?
        if (hasattr(params, 'clip_limit')):
            if (params.clip_limit < len(annotation)):
                annotation = np.random.choice( \
                        annotation, size=params.clip_limit, \
                        replace=False)

        # Initialize some extra attrs for the rosbag
        rosbags[v].codenames = []
        rosbags[v].start_times = []
        rosbags[v].end_times = []
        rosbags[v].labels = []
        rosbags[v].settings = []

        # Loop over all annotations
        i = 0
        for a in annotation:
            # Each 'a' should contain just 3 elements
            try:
                nact = actions.index(a[2])
            except ValueError:
                # this is caught if the annotated action doesn't exist
                # in the possible actions list
                if bm and (a[2] in background_actions):
                    nact = actions.index('bm')
                    nact_real = actions_full.index(a[2])
                    iter_cnt_full[subject, nact_real] += 1
                else:   # fully unknown, skip
                    continue

            #print(clips)
            #print(subject)
            #print(subject_names[subject])
            #print(rosbag)
            #print(a[0])
            #print(a[1])
            #print(nact)

            iter_cnt[subject, nact] += 1
            
            # Set up a new clip object
            clips.append(munch.Munch.fromDict({ \
                'subject_id': -1, 'subject_name': '', 'rosbag': '', \
                'class_label': '', 'iteration': -1}))
            clips[-1].subject_id = subject
            clips[-1].subject_name = subject_names[subject]
            clips[-1].rosbag = rosbag
            clips[-1].frames = os.path.join( \
                    params.extracted_frames_path, \
                    rosbag_basename, \
                    '{:08d}.png')

            # -1 due to indexing style starting from 0 for Python
            clips[-1].startFrame = float(a[0])-1
            clips[-1].endFrame = float(a[1])-1

            if (bm and actions[nact] == 'bm'):
                clips[-1].class_label = 'bm'
                clips[-1].iteration = iter_cnt_full[subject, nact_real]
            else:
                clips[-1].class_label = a[2]
                clips[-1].iteration = iter_cnt[subject, nact]

            clips[-1].class_label = nact
            clips[-1].name = '{}_{}_{}' \
                .format(clips[-1].subject_name, \
                a[2], clips[-1].iteration)

            
            rosbags[v].codenames.append(clips[-1].name)
            rosbags[v].start_times.append(a[0])
            rosbags[v].end_times.append(a[1])
            rosbags[v].labels.append(a[2])
            i += 1
        
        # wipe any zero-length clip lists
        #for i, cl in enumerate(clips):
        #    if len(cl) == 0:
        #        del(clips[i])

    print('Done processing clips.')
    print('Total available clips: {}'.format(len(clips)))
    
    # Set up training/testing parameters
    if (hasattr(params, 'training') and \
            hasattr(params, 'testing')):
        test_subj_names = params.testing
        train_subj_names = params.training
        test_subj_ids = [subject_ids[subject_names.index(name)] \
                for name in test_subj_names]
        train_subj_ids = [subject_ids[subject_names.index(name)] \
                for name in train_subj_names]
    else:
        test_subj_ids = subject_ids
        train_subj_ids = subject_ids
    
    
    #print('DEBUG train/test subjects')
    #print(train_subj_names)
    #print(test_subj_names)
    #print(subject_ids)
    #print(train_subj_ids)
    #print(test_subj_ids)
    #print('---------------')


    #print(type(clips))
    #print(type(clips[0]))
    #print(type(clips[0][0]))
    
    #print([(c.rosbag != '') for c in clips])

    # Prepare the hold-out sets
    splits = []
    for i, tid in enumerate(test_subj_ids):
        splits.append(munch.Munch.fromDict({'training': -1, \
                'testing': -1, 'name': ''}))
        splits[i].testing = idx_sl(clips, 'subject_id', tid)

        non_test_clips = idx_sl(clips, 'subject_id', tid, negate=True)
        splits[i].training = [n for n in non_test_clips \
                if clips[n].subject_id in train_subj_ids]
        
        splits[i].test_subject = tid
        splits[i].name = 'test_{}'.format( \
                subject_names[tid])
        splits[i].msg = 'Leave-one-out test subject: {}'.format( \
                subject_names[tid])
	
        print('--- SPLIT INFO ---')
        print('Test subject index: {}'.format(tid))
        print('Training clips:')
        print(splits[i].training)
        print('Testing clips:')
        print(splits[i].testing)
        


    # Set up the database parameters to return
    db_params = munch.Munch.fromDict({});
    db_params.clips = clips
    db_params.annotation = [c.class_label for c in clips]
    db_params.classes = list(range(n_classes))
    db_params.class_labels = actions
    db_params.subjects = subject_ids
    db_params.subject_names = subject_names
    db_params.splits = splits
    db_params.rosbags = rosbags

    return db_params

