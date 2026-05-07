"""
Compatibility shim.

Training scripts import `binding_data` from repo root.
Re-export the cache-based implementation used by `models/talpha_delta_only`.
"""

from models.talpha_delta_only.binding_data import *  # noqa: F401,F403

