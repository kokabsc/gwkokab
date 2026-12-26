# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Loguru configuration and the exceptions that log themselves.

- :mod:`~gwkokab.utils.logging.exceptions` -- exceptions and warnings that log
  themselves.
- :mod:`~gwkokab.utils.logging.logger` -- loguru configuration, driven by the
  ``GWKOKAB_LOG_*`` environment variables.
"""

from . import exceptions as exceptions, logger as logger
from .exceptions import (
    LoggedAssertionError as LoggedAssertionError,
    LoggedAttributeError as LoggedAttributeError,
    LoggedDeprecationWarning as LoggedDeprecationWarning,
    LoggedFileNotFoundError as LoggedFileNotFoundError,
    LoggedImportError as LoggedImportError,
    LoggedIndexError as LoggedIndexError,
    LoggedKeyError as LoggedKeyError,
    LoggedMixinException as LoggedMixinException,
    LoggedMixinWarning as LoggedMixinWarning,
    LoggedNotImplementedError as LoggedNotImplementedError,
    LoggedRuntimeWarning as LoggedRuntimeWarning,
    LoggedTypeError as LoggedTypeError,
    LoggedUserWarning as LoggedUserWarning,
    LoggedValueError as LoggedValueError,
)
from .logger import log_info as log_info
