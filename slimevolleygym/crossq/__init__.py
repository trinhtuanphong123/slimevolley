"""
Discrete-CrossQ for SlimeVolley (Milestone A).

CrossQ (Bhatt et al., ICLR 2024) is an off-policy actor-critic that drops the
target network and instead stabilises the critic with BatchRenorm + a
"cross-batch" forward pass, reaching high sample efficiency at UTD=1. The
original algorithm is for continuous control; here it is combined with Discrete
SAC (Christodoulou 2019) so it applies to SlimeVolley's discrete action space.

torch / sb3-contrib are imported here (not in the top-level package __init__),
so the core environment stays dependency-light. Import this subpackage only when
you actually train/evaluate CrossQ.
"""
from slimevolleygym.crossq.adapter import SlimeVolleyDiscrete8
from slimevolleygym.crossq.networks import TwinCritic, CategoricalActor
from slimevolleygym.crossq.buffer import ReplayBuffer
from slimevolleygym.crossq.agent import CrossQAgent, CrossQConfig
from slimevolleygym.crossq.policy import CrossQPolicy

__all__ = [
    "SlimeVolleyDiscrete8",
    "TwinCritic",
    "CategoricalActor",
    "ReplayBuffer",
    "CrossQAgent",
    "CrossQConfig",
    "CrossQPolicy",
]
