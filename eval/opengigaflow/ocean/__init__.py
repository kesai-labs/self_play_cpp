# Adapted (eval/README.md): the reference imported the PyTorch policy here (`from . import torch`, and with it the
# simulator binding) whenever torch was installed. nuPlan's planner (cosim/nuplan/planner.py) lives below this
# package and runs without either now (spc_nuplan_server does that work), in an environment that has torch; every user
# of the policy imports opengigaflow.ocean.torch itself.
