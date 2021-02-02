#!/usr/share/python3

# Imports

import os
import numpy as np

# Constants
GROUP_OPTS = ['CG', 'RG']

# Functions

def import_data(file_name, group_by=GROUP_OPTS[0]):
	"""
	Generic file-reading utility function. Gets a comma-separated
	text file and reads the inputs into a list of
	lists and/or numpy-arrays, either in row or column
	groups.

	Inputs:
		file_name: a string, corresponding to the path
			to the input file
		group_by: one of two grouping options, for row- or
			column-based grouping of the inputs
	Outputs:
		A list of numpy-arrays in case the inputs are
		purely numeric, otherwise just a mixed list of
		lists of strings and/or numpy-arrays.
	"""
	# Check for file existence
	if (not os.isfile(file_name)):
		print("File {} not found, cannot import data!"
				.format(file_name))
		raise IOError
	
	# Check for grouping validity:
	if (not group_by in GROUP_OPTS):
		print("Invalid group option: {}, available are: {}"
				.format(group_by, str(GROUP_OPTS)))
		raise ValueError

	# Actually read stuff
	# Which should we wrap:
	#	1. numpy loadtxt
	#	2. numpy fromfile
	#	3. numpy load
	#	4. pandas read_csv












