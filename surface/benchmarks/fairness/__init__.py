"""Protocol-gated Adult and COMPAS benchmark components."""

from .data import FairnessData, load_fairness_data
from .protocol import audit_fairness_protocol

__all__ = ["FairnessData", "audit_fairness_protocol", "load_fairness_data"]
