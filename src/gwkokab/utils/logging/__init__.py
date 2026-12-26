# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Loguru configuration and the exceptions that log themselves.

- :mod:`~gwkokab.utils.logging.exceptions` -- exceptions and warnings that log
  themselves.
- :mod:`~gwkokab.utils.logging.logger` -- loguru configuration, driven by the
  ``GWKOKAB_LOG_*`` environment variables.
"""

from . import exceptions as exceptions, logger as logger
from .logger import log_info as log_info
