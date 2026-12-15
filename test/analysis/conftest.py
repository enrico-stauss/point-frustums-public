import os
import sys

# The analysis jobs import expmgr's framework-free helpers (progress, point cloud encoders, metrics store); expmgr puts
# its Python package on PYTHONPATH when it starts them, the tests take it from the repository
# TEMPORARY: see map/temporary.md (until expmgr is installed in the venv)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "expmgr", "python"))
