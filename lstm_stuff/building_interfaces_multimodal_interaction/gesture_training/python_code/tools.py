#!/usr/share/python3

# Imports

import os

# Functions

def check_paths(path, mode, mute=True):
    """
    This function checks for the FS availability of paths
    stored in a dictionary.

    Inputs:
        path: a dictionary (or Munch) containing either paths or
            other dictionaries. Paths must exist in leaves of the
            implicit tree structure, so that this function can
            be called recursively. All paths are assumed to be
            directory paths, NOT file paths.
        mode: can be one of "check" or "create". If the directory
            exists, both do nothing. If it doesn't, check raises
            an exception, while create attempts to create the
            directory.

    Outputs:
        None, only side-effects.
    """

    # if the input is a path, recur
    if isinstance(path, dict):
        for v in path.values():
            check_paths(v, mode, mute=mute)

    # otherwise actually check
    elif isinstance(path, str):
        if (not os.path.isdir(path)):
            if (mode == 'check'):
                print('Path does not exist: {}' \
                        .format(path))
            elif (mode == 'create'):
                try:
                    os.mkdir(path)
                    if not mute:
                        print("Created path: {}" \
                                .format(path))
                except Exception:
                    print("Cannot create path: {}" \
                            .format(path))
        elif (not mute):
            print('Path exists: {}' \
                    .format(path))
    else:
        print("Unknown mode {} given, expected one of: check, create." \
                .format(mode))
        raise ValueError

