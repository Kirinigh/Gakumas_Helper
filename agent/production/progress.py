"""Local phase diagnostics. Only the Maa route owns visible status messages."""

import logging

_log = logging.getLogger(__name__)


def report(text='', *, page=''):
    if text or page:
        _log.debug('cultivation progress %s %s', page, text)
