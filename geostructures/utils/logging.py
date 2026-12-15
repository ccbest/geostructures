"""Logging utility for geostructures"""

__all__ = ['LOGGER', 'warn_once', 'warn_once_as']

import logging
from typing import Type
import warnings

LOGGER = logging.getLogger('geostructures')
LOGGER.setLevel(logging.WARNING)
_LOG_HANDLER = logging.StreamHandler()
_LOG_FORMATTER = logging.Formatter('[%(levelname)s] %(name)s: %(message)s')
_LOG_HANDLER.setFormatter(_LOG_FORMATTER)
LOGGER.addHandler(_LOG_HANDLER)

_WARNINGS: set = set()


def warn_once(warning: str):
    if warning not in _WARNINGS:
        LOGGER.warning(warning)
        _WARNINGS.add(warning)


def warn_once_as(warning: str, category: Type[Warning], stacklevel: int = 1):
    """
    Give warning as a Python warning of category, once a session (as
    warn_once does), from stacklevel frames above the caller
    """
    if warning not in _WARNINGS:
        warnings.warn(warning, category, stacklevel=stacklevel + 1)
        _WARNINGS.add(warning)
