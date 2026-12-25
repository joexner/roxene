import os
import sys

# Make the test modules importable without an installed package or a
# pytest pythonpath setting (pytest 9 dropped the pythonpath ini option).
sys.path.append(os.path.dirname(__file__))