import os
os.sys.path.append(f"{os.path.dirname(os.path.realpath(__file__))}")
from .geologist import geologist_agent

__all__ = ["geologist_agent"]