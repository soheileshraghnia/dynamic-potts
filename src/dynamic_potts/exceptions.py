"""Custom exceptions for dynamic_potts."""


class DynamicPottsError(Exception):
    """Base class for all dynamic_potts errors."""


class SeedError(DynamicPottsError):
    """Raised when a seed cannot be converted into a random generator."""


class ModelError(DynamicPottsError, ValueError):
    """Raised for invalid model specifications (dimensions, states, parameters)."""


class StateError(DynamicPottsError, ValueError):
    """Raised when a state value is not admissible for a node."""


class ScheduleError(DynamicPottsError):
    """Raised for unknown update schedules or transition mechanisms."""


class EstimationError(DynamicPottsError):
    """Raised when pseudo-likelihood estimation fails or receives invalid data."""
