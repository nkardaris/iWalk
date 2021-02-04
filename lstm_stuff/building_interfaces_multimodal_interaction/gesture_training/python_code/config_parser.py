#!/usr/share/python3

# Imports

import os
import yaml
import munch

from tools import check_paths

"""
Three possible approaches for encapsulating parameters:
    1. Full OOP approach
    Parameters object contains member variables
    of specific parameter batches, which recursively
    contain other sub-batches in mini-classes.
    
    2. Raw dictionary approach
    Just use a dictionary instead, pretty much the
    raw YAML load output.

    3. Hybrid approach
    OOP until some depth, then sub-dictionaries


    MUNCH MODULE
    Gives access to dot accessing like (1) **AND**
    dictionary-style accessing like (2) at the same
    time (it subclasses dict). Builds automatically
    from a YAML dictionary.
"""

# Classes - UNUSED

#class Paths:
#    def __init__(self, yaml_dict):


#class Parameters:
#    """
#    This class offers a simple functionality: it stores
#    a dictionary in an OOP-like format.
#    
#    Example:
#        >>> p = Parameters({'a':1, 'b':2})
#        >>> p.a
#            1
#        >>> p.b
#            2
#    """
#    #def __init__(self, yaml_dict):
#    #    self.paths = Paths(yaml_dict['paths'])
#    #def __init__(self, **entries):
#    #    """
#    #    The constructor directly accesses the internal
#    #    dictionary object of the Python class, updating
#    #    it to match the contents of the entries argument.
#    #    
#    #    Note: the '**' unpacks the dictionary into keyword
#    #    arguments that can be used by the update method.
#    #    """
#    #    self.__dict__.update(entries)
#
#    def __init__(self, yaml_dict):
#        pass        

# Functions

def sanitize(params):
    """
    Takes a Munch of the parameters and sanitizes them,
    based on project-specific rules.
    """
    if (not hasattr(params.paths, 'code')):
        params.paths.code = './'

    if (hasattr(params.classification, 'combine')):
        if (not params.classification.combine):
            params.classification.combine_descriptors = []  # this is arbitrary
    else:
        params.classification.combine = False   # this has been altered from the MatLab source
        params.classification.combine_descriptors = []  # also arbitrary
    
    if (params.encoding.type == 'fisher' and params.encoding.K > 512):
        print("Really? So many gaussians?")
        # TODO what system behavior do we want here?
    elif (params.encoding.type == 'BoVW' and params.encoding.K < 4000):
        print("Really? So few k-means centers?")


    if (params.encoding.type == 'vlad' and \
            not hasattr(params.paths, 'vlfeat')):
        print('VLAD: You should specify the VLFeat package path as in ''paths:vlfeat'' path')
        raise ValueError

    if ((params.encoding.type == 'fisher' or \
            params.encoding.type == 'vlad') and \
            params.classification.kernel != 'Linear'):
        print('Fisher or VLAD: only Linear is supported')
        raise ValueError
    elif (params.encoding.type == 'BoVW' and \
            params.classification.kernel == 'Linear'):
        print('BoVW: Linear kernel is not supported')
        raise ValueError

    if ((params.encoding.type == 'BoVW' or \
            params.encoding.type == 'vlad') and \
            params.encoding.pca_factor<1):
        print('BoVW or VLAD: PCA is not supported')
        raise ValueError

    if ((params.encoding.type == 'fisher' or \
            params.encoding.type == 'vlad') and \
            params.pyramids):
        print('Fisher Vector or VLAD: spatio-tenporal pyramids are not supported. Ignoring s.t. pyramids')

    if (hasattr(params, 'use_disk') and params.use_disk):
        print('You used the "params.features.use_disk" flag. Make sure you have WRITE permissions to the db path.\n')

    if hasattr(params, 'reuse'):
        if not hasattr(params.reuse, 'features'):
            params.reuse.features = 0
        if not hasattr(params.reuse, 'encodings'):
            params.reuse.encodings = 0
        if not hasattr(params.reuse, 'codebooks'):
            params.reuse.codebooks = 0
    else:
        params.reuse.features = 0
        params.reuse.encodings = 0
        params.reuse.codebooks = 0


    # Experiment's codename
    experiment_string = params.basename
    msg_fmt = ' '*14+"Experiment Codename is {}"+' '*14+'\n'
    msg = msg_fmt.format(experiment_string)
    msg_size = len(msg)
    print('-'*msg_size)
    print(msg)
    print('-'*msg_size+'\n')

    # Configure Channels + Spatio-Temporal Pyramids
    lpfd = len(params.features.descriptors)
    if hasattr(params, 'grids'):
        # TODO this is unclear - use "another_sample_config.yaml"
        #params.grids = cell2mat(params.grids)

        params.pyramids = True
        grids = params.grids
        params.encoding.num_grids = len(grids)
        
        # TODO What is this function?
        #grids = configure_st_pyramids(grids) 

        channels = [munch.Munch.fromDict( \
                {'name':'', 'grid':-1, 'grid_name':'', \
                'descriptor':''})] * \
                (len(grids)*lpfd)

        for g in range(len(grids)):
            for d in range(lpfd):
                iCh = (g-1)*lpfd
                channels[iCh].grid = grids[g]
                channels[iCh].grid_name = "h{}v{}t{}".format( \
                        grid[g].h, grids[g].v, grids[g].t)
                channels[iCh].descriptor = \
                        params.features.descriptors[d]
                channels[iCh].name = \
                        "{}_{}".format(channels[iCh].grid_name, \
                        params.features.descriptors[d])

        grids_str = ''
        # TODO this '+=' is arbitrary, it didn't make sense before
        for i in range(len(params.encoding.num_grids)):
            grids_str += grids_str + \
                    str(grids[i].h) + \
                    str(grids[i].v) + \
                    str(grids[i].t)

    else:
        channels = [munch.Munch.fromDict( \
                {'name': '', 'descriptor': ''})] * lpfd
        for d in range(lpfd):
            channels[d].descriptor = params.features.descriptors[d]
            channels[d].name = params.features.descriptors[d]
        
        params.pyramids = False
        grids_str = '0'

    params.channels = channels


    # Setting other paths automatically
    params.paths.expRoot = os.path.join( \
            params.paths.root, experiment_string)
    if (not hasattr(params.paths, 'training')):
        params.paths.training = os.path.join( \
                params.paths.expRoot, \
                params.dataset.name, \
                'training')

    if (not hasattr(params.paths, 'encodings')):
        params.paths.encodings = os.path.join( \
                params.paths.expRoot, \
                params.dataset.name, \
                'encodings')

    if (not hasattr(params.paths, 'testing')):
        params.paths.testing = os.path.join( \
                params.paths.expRoot, \
                params.dataset.name, \
                'testing')

    if (not hasattr(params.paths, 'features')):
        params.paths.features = os.path.join( \
                params.paths.expRoot, \
                params.dataset.name, \
                'features')

    # TODO this path is differently built, is it OK?
    if (not hasattr(params.paths, 'logs')):
        params.paths.logs = os.path.join( \
                params.paths.root, 'logs')

    # TODO - uncomment for full functionality
    #check_paths(params.paths, 'create')
    params.features.path = params.paths.features

    return params


def read_params(yaml_file, do_sanitize=True):
    """
    Takes a YAML input file and recursively generates an
    object hierarchy with dot addressing for its fields.
    If sanitize is True, also applies sanitization rules
    to the parameters it read, otherwise they pass exactly
    as they are.

    WARNING: The YAML file should contain NO LISTS except
        at the leaf level, because the recursion of the
        Munch module doesn't go into lists so dot access
        to list elements will fail!


    Example YAML file contents:
    
    parameters:
        name: foo
        val1: 2.5
        other:
            val2: 5

    Example usage:
    
    params = read_params(<file_path>)
    params.parameters.name
        > 'foo'
    params.parameters.other.val2
        > 5

    """

    # Open the file
    with open(yaml_file, 'r') as fin:

        # Load the dictionary
        param_dict = yaml.load(fin)

        # Recursively convert the elements into Munch format
        params = munch.Munch.fromDict(param_dict)
        
        # If the params require sanitization, do it
        if (do_sanitize):
            params = sanitize(params)

        # Return the Munch results
        return params









