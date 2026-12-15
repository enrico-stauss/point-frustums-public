"""
The analysis jobs of a checkpoint that expmgr starts (declared as `[[jobs]]` in expmgr.toml): `render` (point cloud
frames into the run's metrics store) and `ledger` (the object ledger of the Duel, schema `expmgr.ledger/2`). They run
in the experiment's code with expmgr's Python package on the path (its progress helpers and point cloud encoders).
"""
