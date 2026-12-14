"""Configure Matplotlib CJK + Latin font cleanly on Linux (ROCm containers) and macOS without warnings."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

WORKSHOP_ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = (
    str(WORKSHOP_ROOT / "assets" / "wqy-microhei.ttc"),
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
)


def apply_workshop_plot_style() -> str:
    chosen = "DejaVu Sans"
    for p in CANDIDATES:
        if Path(p).is_file():
            font_manager.fontManager.addfont(p)
            chosen = font_manager.FontProperties(fname=p).get_name()
            break
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    return chosen
