# Copyright 2026 The GWFlex Authors
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from GWFlex (gwflex/log.py) for GWKokab.

"""What a run leaves behind besides its answer.

An analysis can walk for hours or days, and nobody watches one from beginning to end.
What is asked of it afterwards -- which version of the package, on which device, with
which configuration files, whether it finished or was killed -- is not something a
terminal's scrollback answers a week later, and the HDF5 file the run wrote answers it
only in part: that file holds the samples, and this one holds how they were arrived at.

So every analysis and synthetic-data console script, and
:func:`~gwkokab.utils.neural.train.train_regressor`, runs inside :func:`run_log`, which
writes the same lines to a ``.log`` file and to the terminal. Two sinks and not one
because they are read at two different moments, and neither of them buffers: the terminal
is watched while the run is happening, the file is read once it is over or once it has
died, and a killed run should leave everything it said rather than an empty file that a
buffer was still holding. The terminal sink resolves ``sys.stderr`` at every record
rather than holding the stream it was added with, so a log survives whatever has
redirected the terminal since, and it writes around any ``tqdm`` bar that is being drawn
there.

Warnings and errors are Python's own: code here warns with :func:`warnings.warn` and
raises built-in exceptions, and Python shows both on the terminal as it always does. For
as long as a :func:`run_log` block is open, each is copied into the file as well.

The records are ``loguru``'s, and the sinks added here are filtered on this package's
name: a caller's own loguru configuration is neither replaced nor written to twice, and
``logger.disable("gwkokab")`` makes the package silent -- a silenced package writes no
file at all rather than an empty one. The one global thing this module does is remove
loguru's own default handler the first time it installs a sink, because that handler is
on the terminal too and every line would otherwise be printed twice.

Everything else is the environment's to say:

``GWKOKAB_LOG_LEVEL``
    The lowest severity that is reported, one of ``TRACE``, ``DEBUG``, ``INFO``,
    ``SUCCESS``, ``WARNING``, ``ERROR``, ``CRITICAL``; by default ``INFO``. The file is
    kept at ``DEBUG`` whenever this is coarser than that, since the file is the one read
    after the fact and the terminal is the one being watched.
``GWKOKAB_LOG_DIR``
    The directory the file goes in, by default ``./logs``, created when it is written
    to.
``GWKOKAB_LOG_FILE``
    The file itself, which pins it across runs instead of naming a new one each time. By
    default a run is named for the script that opened it and the moment it opened.
``GWKOKAB_DEBUG``
    Puts the source file and line of every record in front of its message. It does not
    change which records are reported.
"""

import contextlib
import dataclasses
import datetime
import functools as ft
import os
import platform
import sys
import time
import warnings
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, SupportsFloat

from loguru import logger
from tqdm import tqdm

from .version import __version__


#: The package's name, which is what every sink added here is filtered on and what
#: ``logger.disable`` is given to silence it.
NAME = "gwkokab"

#: The severities, coarsest last. ``GWKOKAB_LOG_LEVEL`` is one of these.
LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")

#: How wide a horizontal rule is, and so how wide a log line means to be. Narrower than
#: the source's 88 columns because a log line carries a timestamp and a severity in
#: front of the message, and the two together are most of the difference.
WIDTH = 72

#: How wide the value column of a progress line is. A ``{:.10e}`` with its sign and a
#: three-digit exponent -- ``-1.2345678901e+100`` -- is eighteen characters, so both
#: renderings :class:`Progress` writes fit it and the lines stay aligned.
_VALUE_WIDTH = 18


def timestamp() -> str:
    """The moment, as the ``YYYYmmddTHHMMSS`` a filename can carry.

    Returns
    -------
    str
        Local time, to the second. Two runs a second apart get two files; two runs in
        the same second are the same run being started twice, and share one.
    """
    return datetime.datetime.now().strftime(r"%Y%m%dT%H%M%S")


def rule(title: str = "") -> str:
    """A horizontal rule :data:`WIDTH` wide, with ``title`` set into its left end.

    Parameters
    ----------
    title : str, optional
        What the section below the rule is. Empty draws a plain rule.

    Returns
    -------
    str
        The rule, as one line without its newline.
    """
    if not title:
        return "=" * WIDTH
    return f"== {title} ".ljust(WIDTH, "=")


def format_duration(seconds: SupportsFloat) -> str:
    """A number of seconds as the coarsest reading of it that is still exact enough.

    Sub-minute durations keep a decimal, because that is the range where a fit's first
    steps are timed; above a minute the tenths are noise and the hours are what is being
    read.

    Parameters
    ----------
    seconds : SupportsFloat
        How long, in seconds. A value that is not finite reads as ``"?"``, which is what
        an estimate made before anything has been timed amounts to.

    Returns
    -------
    str
        Something like ``"4.2s"``, ``"3m 07s"`` or ``"2h 41m 09s"``.
    """
    value = float(seconds)
    if value != value or value in (float("inf"), float("-inf")):
        return "?"
    if value < 60.0:
        return f"{value:.1f}s"
    minutes, second = divmod(int(value), 60)
    hour, minute = divmod(minutes, 60)
    if hour:
        return f"{hour:d}h {minute:02d}m {second:02d}s"
    return f"{minute:d}m {second:02d}s"


def record_format(record: Mapping[str, Any], *, show_path: bool = False) -> str:
    """The format string one record is rendered through.

    A function rather than a constant because what a line carries is decided per record:
    ``show_path`` needs the record's own file to shorten it, and the shortening -- a
    path relative to the working directory, or from ``site-packages`` down -- is what
    keeps the column narrow enough to be worth having.

    Parameters
    ----------
    record : Mapping[str, Any]
        The record loguru is about to render.
    show_path : bool, optional
        Whether to put the source file and line in front of the severity. Off by
        default, and turned on by ``GWKOKAB_DEBUG``.

    Returns
    -------
    str
        A loguru format string, with the line ending and the ``{exception}`` field a
        callable format has to supply for itself.
    """
    fields = ["<light-black>{time:YYYY-MM-DD HH:mm:ss.SSS}</light-black>"]
    if show_path:
        path = record["file"].path
        if "site-packages" in path:
            short_path = path.split("site-packages")[1][1:]
        else:
            short_path = os.path.relpath(path)
        record["extra"]["short_path"] = short_path
        fields.append("<cyan>{extra[short_path]:<55}</cyan>:<cyan>{line:<5}</cyan>")
    fields.append("<level>{level: <8}</level>")
    fields.append("<level>{message}</level>")
    # A format given as a function is handed to loguru as it stands, so the line ending
    # and the traceback of whatever was being logged are this function's to supply.
    return " | ".join(fields) + "\n{exception}"


def _flag(name: str) -> bool:
    """An environment variable read as a switch."""
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _level() -> str:
    """``GWKOKAB_LOG_LEVEL``, checked.

    Raises
    ------
    ValueError
        If the variable is set to something that is not a severity.
    """
    level = os.environ.get("GWKOKAB_LOG_LEVEL", "INFO").strip().upper()
    if level not in LEVELS:
        raise ValueError(
            f"GWKOKAB_LOG_LEVEL is '{level}', which is not a severity; it is one of"
            f" {', '.join(LEVELS)}"
        )
    return level


def _file_level(level: str) -> str:
    """``level``, or ``DEBUG`` where that keeps more.

    The file is read after the run and the terminal is watched during it, so the two
    want different amounts: the bookkeeping is worth having in the record and is not
    worth scrolling past. A caller who asked for ``TRACE`` asked
    for it everywhere, so this only ever lowers the threshold.
    """
    return "DEBUG" if logger.level(level).no > logger.level("DEBUG").no else level


def _log_file(algorithm: str) -> Path:
    """Where this run's file goes.

    ``GWKOKAB_LOG_FILE`` names it outright, and an absolute name there is taken as it
    stands; otherwise it is named for the algorithm that opened the log and the moment
    it did, which is what keeps two runs in one directory from being one file.
    """
    directory = Path(os.environ.get("GWKOKAB_LOG_DIR", "logs"))
    name = os.environ.get("GWKOKAB_LOG_FILE", "").strip()
    return directory / (name or f"{NAME}_{algorithm}_{timestamp()}.log")


def _terminal(message: str) -> None:
    """One record onto the terminal, flushed.

    ``sys.stderr`` is looked up per record rather than held from when the sink was
    added, because what the terminal *is* changes underneath a long-lived sink -- a test
    runner swaps it per test, a notebook per cell -- and a sink holding the stream it
    was born with writes into a file somebody has since closed. Flushing per record is
    the other half of the same thing: a terminal is watched while the run is happening,
    and a line that arrives when its buffer fills arrives at the wrong time or not at
    all.

    The write goes through :meth:`tqdm.tqdm.write`, which clears the bars drawn on the
    terminal and redraws them below the line. The samplers and the synthetic-data
    generators draw one while they log, and a plain write would land in the middle of
    it.
    """
    stream = sys.stderr
    if stream is None:
        return
    tqdm.write(message, file=stream, end="")
    stream.flush()


def _for_terminal(record: Mapping[str, Any]) -> bool:
    """Whether a record is this package's and is not already on the terminal.

    Python prints a warning and an uncaught exception itself, so the records of those
    two are marked ``file_only`` and kept off the terminal, where they would be a second
    copy.
    """
    return (
        f"{record['name']}.".startswith(f"{NAME}.")
        and "file_only" not in record["extra"]
    )


@dataclasses.dataclass
class _State:
    """The sinks this module has installed, and the file they are writing to.

    Module-level and not passed around, because there is one terminal and one process.
    Holding the handler ids rather than clearing loguru wholesale is what keeps
    :func:`stop` to the sinks this module added, and a study that runs one algorithm
    after another to one file and one
    environment banner rather than one of each per algorithm.
    """

    handlers: tuple[int, ...] = ()
    path: Path | None = None


_state = _State()


def start(algorithm: str = NAME) -> Path:
    """Install the package's sinks, if they are not installed already.

    Idempotent, and the first call is the one that decides where the file goes:
    everything afterwards in the same process appends to it, so a study made of
    several runs leaves one record of itself. :func:`stop`
    is how a caller who wants the next algorithm in a file of its own gets one.

    Loguru's own default handler is removed here, once. It writes to the terminal too,
    so leaving it would print every line of every run twice; a caller who has already
    replaced it is unaffected, and a caller who wants it keeps it by adding it back.

    Parameters
    ----------
    algorithm : str, optional
        What the file is named for, when ``GWKOKAB_LOG_FILE`` does not name it outright.

    Returns
    -------
    Path
        The file the log is being written to. It is not created until the first record
        reaches it, so a silenced package leaves nothing behind.
    """
    if _state.path is not None:
        return _state.path
    level = _level()
    fmt = ft.partial(record_format, show_path=_flag("GWKOKAB_DEBUG"))
    with contextlib.suppress(ValueError):
        logger.remove(0)
    path = _log_file(algorithm)
    _state.handlers = (
        logger.add(
            _terminal,
            level=level,
            format=fmt,
            filter=_for_terminal,
            colorize=sys.stderr is not None and sys.stderr.isatty(),
            backtrace=False,
            diagnose=False,
        ),
        logger.add(
            path,
            level=_file_level(level),
            format=fmt,
            filter=NAME,
            colorize=False,
            backtrace=False,
            diagnose=False,
            # Opened at the first record and line-buffered from then on: nothing is
            # created by a run that says nothing, and nothing is held by one that dies.
            delay=True,
            buffering=1,
            encoding="utf-8",
        ),
    )
    _state.path = path
    log_environment()
    return path


def stop() -> None:
    """Remove the sinks :func:`start` installed, closing the file.

    The next algorithm to run opens a new one. Nothing to do when none are installed, so
    this is safe to call twice and safe to call first.
    """
    for handler in _state.handlers:
        with contextlib.suppress(ValueError):
            logger.remove(handler)
    _state.handlers = ()
    _state.path = None


def log_environment() -> None:
    """The versions, the devices and the flags the run is happening under.

    Written once per log, at the top, because it is what a failure a week old is read
    against: a run that ran out of memory on a card with three other processes on it and
    a run that ran out of memory on an empty one are two different bugs, and the log is
    where the difference is still visible.

    JAX is imported here rather than at the top of the module so that importing
    :mod:`gwkokab.log` costs nothing -- by the time an algorithm has opened a log, JAX is
    long since imported anyway.
    """
    import jax
    import jaxlib
    from jax.extend.backend import get_backend

    logger.info(rule("environment"))
    logger.info("gwkokab {}", __version__)
    logger.info(
        "python {} ({}) on {}",
        platform.python_version(),
        platform.python_implementation(),
        platform.platform(),
    )
    logger.info("jax {} | jaxlib {}", jax.__version__, jaxlib.__version__)
    try:
        backend = get_backend()
    except Exception as e:  # pragma: no cover - a backend that will not load
        logger.warning("the JAX backend would not load: {}", e)
    else:
        logger.info(
            "backend {} ({}), x64 {}",
            backend.platform,
            getattr(backend, "platform_version", "version unknown"),
            "enabled" if jax.config.jax_enable_x64 else "disabled",
        )
    for device in jax.devices():
        logger.info(
            "device {}: {} on {}, process {}",
            device.id,
            device.device_kind,
            device.platform,
            device.process_index,
        )
    for name in ("JAX_PLATFORMS", "XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION"):
        if (value := os.environ.get(name)) is not None:
            logger.info("{}={}", name, value)


def _describe(details: Mapping[str, Any]) -> Iterator[str]:
    """A run's settings as one aligned line each, in the order they were given."""
    if not details:
        return
    width = max(len(name) for name in details)
    for name, value in details.items():
        yield f"  {name.replace('_', ' '):<{width}} : {value}"


@contextlib.contextmanager
def _warnings_logged() -> Iterator[None]:
    """Copy Python's warnings into the log file for the length of the block.

    Python still shows each one as it would have without a log. Every warning that
    passes the caller's filters is copied, whichever library issued it, because a
    warning from JAX is as much a part of what happened as one from here. The records
    are this module's, which is what gets them past the sinks' filter, so each line
    names the category and the place the warning came from.
    """
    show = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None) -> None:
        """Show one warning as Python would, and log it."""
        show(message, category, filename, lineno, file, line)
        logger.bind(file_only=True).warning(
            "{}: {} ({}:{})", category.__name__, message, filename, lineno
        )

    warnings.showwarning = showwarning
    try:
        yield
    finally:
        warnings.showwarning = show


@contextlib.contextmanager
def run_log(algorithm: str, /, **details: Any) -> Iterator[Path]:
    r"""One algorithm's stretch of the log: what it was asked for, and what became of it.

    The wrapper the console scripts run inside. It writes a heading, the settings it was given, and -- on the way out -- how long it took, or
    what stopped it and after how long. Only the first of them names the file, so
    several runs in one process are one log with a heading each, and a failed run is a log ending in the traceback that killed it
    rather than in silence.

    Python warnings issued inside the block, and the exception that ends it, are shown by
    Python as usual and copied into the file.

    Parameters
    ----------
    algorithm : str
        What is being run, which names the heading, and names the file too when this is
        the block that opens the log.
    **details : Any
        The settings worth having beside the result, rendered one aligned line each in
        the order given. Anything with a ``__str__``; numbers read better pre-formatted,
        since a step count is easier to read as ``50,000``.

    Yields
    ------
    Path
        The file the log is being written to.
    """
    path = start(algorithm)
    started = time.monotonic()
    try:
        logger.info(rule(algorithm))
        for line in _describe(details):
            logger.info(line)
        with _warnings_logged():
            yield path
    except BaseException as error:
        logger.bind(file_only=True).opt(exception=True).error(
            "{} stopped after {} with {}: {}",
            algorithm,
            format_duration(time.monotonic() - started),
            type(error).__name__,
            error,
        )
        raise
    else:
        logger.success(
            "{} finished in {}", algorithm, format_duration(time.monotonic() - started)
        )


class Progress:
    """A loop saying where it is, at a cadence that does not depend on how long it is.

    A fit is between a thousand and a million updates and a line per update is not a log
    anybody reads; a fixed interval of steps is a log that is a page long for one fit
    and a megabyte for the next. So the stride is derived from the total: a hundred
    lines, whatever the fit, plus the last one, and each of them carries the number the
    loop is walking and how much longer that leaves.

    The number is rendered one of two ways, and which is the caller's to say once, when
    the loop starts. A loss has no scale known in advance -- a Poisson likelihood over a
    catalogue is in the thousands, a toy's is near zero -- so it is written in
    scientific notation, where every line carries the same digits whatever its
    magnitude. A count or a step size is a number whose range the caller already knows,
    and reads better plain: an integer as an integer, a float as a float. Both go into a
    column of one fixed width, so the lines stay aligned whichever was asked for.

    Only a logged step reads its value, and reading it is a device-to-host copy that
    blocks until the update it belongs to has run. That is one sync per line rather than
    one per update, which is the cost of a hundred of them over a whole fit and is why
    this is checked before the value is touched rather than after.

    The stride can be stated instead of derived (``every``), for a loop the caller means
    to read closely -- a chain of a hundred thousand states whose potential is wanted
    every ten of them, where the derived stride would be a thousand. The last step is
    reported either way. A stated stride is as many lines and as many syncs as the loop
    is long divided by it, and that is the caller's to weigh.
    """

    def __init__(
        self,
        total: int,
        *,
        what: str = "loss",
        scientific: bool = True,
        lines: int = 100,
        every: int | None = None,
    ) -> None:
        """
        Parameters
        ----------
        total : int
            How many steps the loop will take.
        what : str, optional
            What the number at each step is called, by default ``"loss"``.
        scientific : bool, optional
            Whether the number is written in scientific notation, by default it is,
            since by default it is a loss and a loss has no scale known before the fit.
            ``False`` writes it plain -- an ``int`` as an integer, anything else as a
            float -- for a value whose range the caller already knows.
        lines : int, optional
            Roughly how many lines the whole loop should be worth, by default a hundred.
            Not read when ``every`` is given.
        every : int | None, optional
            A stride in steps, stated: a line every ``every`` steps and one at the last,
            however long the loop. By default ``None``, and the stride is derived from
            ``total`` and ``lines``.

        Raises
        ------
        ValueError
            If ``every`` is given and is not positive.
        """
        if every is not None and every < 1:
            raise ValueError(
                f"a line every so many steps is at least every one; got {every}"
            )
        self.total = total
        self.what = what
        self.scientific = scientific
        self.stride = every if every is not None else max(1, total // max(1, lines))
        self.started = time.monotonic()
        self._total = f"{total:,}"

    def _render(self, value: SupportsFloat) -> str:
        """``value`` as the text the line carries, right-aligned into its column.

        The ``float`` here is the one device-to-host copy a reported step pays, so it is
        reached only from :meth:`record` and only after the stride check. An ``int`` is
        checked before it is touched, so a plain count prints as ``42`` and not
        ``42.0``.
        """
        if self.scientific:
            text = f"{float(value):.10e}"
        elif isinstance(value, int):
            text = f"{value:,d}"
        else:
            text = f"{float(value):g}"
        return text.rjust(_VALUE_WIDTH)

    def record(self, step: int, value: SupportsFloat) -> None:
        """Report ``step``, if it is one of the ones being reported.

        Parameters
        ----------
        step : int
            Which step has just been taken, counted from zero.
        value : SupportsFloat
            The loss, or whatever the loop is walking. Read only on a step that is being
            reported.
        """
        if step % self.stride and step != self.total - 1:
            return
        done = step + 1
        elapsed = time.monotonic() - self.started
        rate = done / elapsed if elapsed > 0.0 else float("inf")
        logger.info(
            "step {} / {} | {} {} | eta {}",
            f"{done:,}".rjust(len(self._total)),
            self._total,
            self.what,
            self._render(value),
            format_duration((self.total - done) / rate if rate > 0.0 else float("inf")),
        )
