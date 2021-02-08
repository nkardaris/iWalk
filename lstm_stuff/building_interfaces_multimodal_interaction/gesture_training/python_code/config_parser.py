#!/usr/share/python3

# Imports

import os
import yaml
import munch

from tools import check_paths

# Functions

def sanitize(params):
    """
    Takes a Munch of the parameters and sanitizes them,
    based on project-specific rules.
    """
    if (not hasattr(params.paths, 'code')):
        params.paths.code = './'

    if hasattr(params, 'reuse'):
        if not hasattr(params.reuse, 'features'):
            params.reuse.features = 0
    else:
        params.reuse.features = 0
        
    # Experiment's codename
    experiment_string = params.basename
    msg_fmt = ' '*14+"Experiment Codename is {}"+' '*14+'\n'
    msg = msg_fmt.format(experiment_string)
    msg_size = len(msg)
    print('-'*msg_size)
    print(msg)
    print('-'*msg_size+'\n')

    # Setting other paths automatically
    params.paths.expRoot = os.path.join( \
            params.paths.root, experiment_string)
    if (not hasattr(params.paths, 'training')):
        params.paths.training = os.path.join( \
                params.paths.expRoot, \
                params.dataset.name, \
                'training')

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

    #if (not hasattr(params.paths, 'logs')):
    #    params.paths.logs = os.path.join( \
    #            params.paths.root, 'logs')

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









