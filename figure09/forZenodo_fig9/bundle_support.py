"""Portable paths and font selection for this figure bundle."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent


def data_root():
    return Path(os.environ.get('FIGURE_WORK_DIR', PACKAGE_ROOT)).expanduser().resolve()


def figure_font():
    from matplotlib import font_manager
    try:
        path = font_manager.findfont('Times New Roman', fallback_to_default=False)
        return 'Times New Roman', path
    except ValueError:
        path = font_manager.findfont('STIXGeneral', fallback_to_default=False)
        return 'STIXGeneral', path
