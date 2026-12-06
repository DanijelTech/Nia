"""Concrete, runnable reference domains."""
from .base import TabularDomain
from .chemistry import MassActionDomain
from .electrical import OhmDomain
from .geology import DarcyDomain
from .ideal_gas import IdealGasDomain
from .pendulum import PendulumDomain

__all__ = [
    "TabularDomain", "IdealGasDomain", "OhmDomain", "PendulumDomain",
    "MassActionDomain", "DarcyDomain",
]
