"""Read-only portrait hints for the 720 × 1280 H.I.F. idol overview.

No input, selection, OCR override or mutation of the installed Hiro bank. A
candidate is only a location for the player to inspect. The selected idol
and title still have to be independently confirmed on the preparation page.
"""
from __future__ import annotations

import re
import stat
import struct
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2] / ".local" / "hif-portraits"
_CARD = re.compile(r"i_card-(?:skin-)?([a-z0-9]+-[0-9]+-[0-9]+)")
_COLUMNS = (30, 200, 371, 541)
_TOP, _BOTTOM = 568, 992
_MAX_FILES = 4
_MAX_BYTES = 3 * 1024 * 1024
# Conservative preview gates, not calibrated probabilities. A brighter
# reference cannot restore image detail lost to clipping before capture.
_MAX_WHITE = .36
_MIN_SCORE = .76
_MARGIN = .1


def _result(reason, *, box=None, score=0., clipped=0.):
    return dict(status="candidate" if box else "rejected", reason=reason,
                box=box, score=round(float(score), 4), clipped=round(float(clipped), 4))


def _validate_file(path, *, directory=False):
    info = path.lstat()
    if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or path.resolve(strict=True) != path
            or not (stat.S_ISDIR(info.st_mode) if directory else
                    stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= _MAX_BYTES)):
        raise ValueError("invalid reference path")


def _png(path):
    _validate_file(path)
    with path.open("rb") as f:
        blob = f.read(_MAX_BYTES + 1)
    if not 33 <= len(blob) <= _MAX_BYTES or not blob.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        raise ValueError("invalid portrait")
    w, h = struct.unpack_from(">II", blob, 16)
    if not _dimensions(w, h):
        raise ValueError("invalid portrait dimensions")
    ref = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
    if ref is None or ref.shape[:2] != (h, w) or ref.ndim != 3 or ref.dtype != np.uint8:
        raise ValueError("invalid portrait pixels")
    if ref.shape[2] == 4:
        if not np.all(ref[h//4:3*h//4, w//12:w-w//12, 3] == 255):
            raise ValueError("transparent portrait interior")
        ref = ref[:, :, :3]
    return ref


def _dimensions(w, h):
    return 96 <= w <= 1200 and 128 <= h <= 1600 and abs(w / h - .75) <= .025


def _bgr(image):
    return isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3


def _white(image):
    return float(np.mean(np.min(image, axis=2) >= 250))


def _structure(image):
    # Compare direction as well as intensity so different cards with the
    # same palette or portrait badges do not all look like the same face.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)
    return cv2.merge((gray / 192., np.tanh(dx / 18.), np.tanh(dy / 18.)))


def _panels(features):
    h, w = features.shape[:2]
    for y in range(2):
        for x in range(3):
            yield features[y*h//2:(y+1)*h//2, x*w//3:(x+1)*w//3, 1:]


def _confirmed(template, patch):
    # Require matching local edges in several parts of the inner picture.
    matched = set()
    for i, (a, b) in enumerate(zip(_panels(template), _panels(patch), strict=True)):
        if min(a.std(), b.std()) < .06:
            continue
        if float(cv2.matchTemplate(a, b, cv2.TM_CCORR_NORMED)[0, 0]) >= .57:
            matched.add(i)
    return len(matched) >= 4 and len({i % 3 for i in matched}) == 3


def _scan(screen, reference):
    for w in (140, 144, 148, 152):
        h = round(w * 4 / 3)
        # Exclude the top badge and lower controls. The last visible row's
        # central 45% is still above the filter bar at every supported scale.
        u, v, end = w // 12, h // 4, 7 * h // 10
        scaled = cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)
        tpl = _structure(scaled)[v:end, u:w-u]
        if tpl[:, :, 1:].std() < .07:
            continue
        for column in _COLUMNS:
            x = column + u - 4
            strip = screen[v:, x:x + tpl.shape[1] + 12]
            scores = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
            # One competing row per column is enough to disqualify a tie.
            for _ in range(2):
                _, value, _, (dx, dy) = cv2.minMaxLoc(scores)
                if value < _MIN_SCORE - _MARGIN:
                    break
                left, top = x + dx - u, _TOP + dy
                rect = [left, top, left + w, min(_BOTTOM, top + h)]
                patch = strip[dy:dy+tpl.shape[0], dx:dx+tpl.shape[1]]
                if _confirmed(tpl, patch):
                    yield float(value), rect
                scores[max(0, dy-74):dy+75, :] = -1


def preview_with_references(image, references):
    """Return a JSON-compatible hint for a caller-confirmed list, never a tap."""
    if not _bgr(image) or image.shape != (1280, 720, 3):
        return _result("shape")
    clipped = _white(image[_TOP:_BOTTOM, 26:696])
    if clipped >= _MAX_WHITE:
        return _result("frame_clipped", clipped=clipped)
    if not isinstance(references, (list, tuple)) or len(references) > _MAX_FILES:
        return _result("bad_reference", clipped=clipped)
    if not references:
        return _result("missing_reference", clipped=clipped)
    screen = _structure(image[_TOP:_BOTTOM])
    scores = []
    for ref in references:
        if not _bgr(ref) or not _dimensions(ref.shape[1], ref.shape[0]):
            return _result("bad_reference", clipped=clipped)
        h, w = ref.shape[:2]
        inner = ref[h//4:3*h//4, w//12:w-w//12]
        if _white(inner) >= _MAX_WHITE:
            return _result("reference_clipped", clipped=clipped)
        if _structure(inner)[:, :, 1:].std() < .07:
            return _result("bad_reference", clipped=clipped)
        scores.extend(_scan(screen, ref))
    if not scores:
        return _result("weak_match", clipped=clipped)
    score, rect = max(scores)
    if score < _MIN_SCORE:
        return _result("weak_match", score=score, clipped=clipped)
    left, top, right, bottom = rect
    for second, box in scores:
        if abs(left-box[0]) > 20 or abs(top-box[1]) > 74:
            if second >= _MIN_SCORE or score - second < _MARGIN:
                return _result("ambiguous", score=score, clipped=clipped)
    width = right - left
    cut = image[top+width//3:min(bottom, top+width), left+width//12:right-width//12]
    if _white(cut) >= _MAX_WHITE:
        return _result("frame_clipped", score=score, clipped=clipped)
    return _result("require_title_and_idol", box=rect, score=score, clipped=clipped)


def preview_portrait(image, idol, *, root=None):
    """Load only local PNG references for the requested card, independent of Hiro."""
    match = _CARD.fullmatch(idol) if isinstance(idol, str) else None
    if match is None:
        return _result("bad_reference")
    base = _ROOT if root is None else Path(root).absolute()
    try:
        _validate_file(base, directory=True)
        folder = base / ("i_card-" + match.group(1))
        _validate_file(folder, directory=True)
        files = []
        for path in folder.iterdir():
            if path.suffix.lower() == ".png":
                files.append(path)
                if len(files) > _MAX_FILES:
                    return _result("bad_reference")
        refs = [_png(f) for f in sorted(files)]
        return preview_with_references(image, refs)
    except FileNotFoundError:
        return preview_with_references(image, [])
    except (OSError, RuntimeError, ValueError, cv2.error):
        return _result("bad_reference")
