"""Interactive Facial Behaviour Refinement (paper Sec. 4.3).

Blocks:
    SFBG  Silent Facial Behaviour Generation
    RFBG  Responsive Facial Behaviour Generation
    TCR   Temporal Continuity Refinement
"""

from .rfbg import RFBG, RFBGConfig
from .sfbg import SFBG, SFBGConfig
from .tcr import apply_tcr, blend_boundary, gaussian_alpha

__all__ = [
    "apply_tcr",
    "blend_boundary",
    "gaussian_alpha",
    "RFBG",
    "RFBGConfig",
    "SFBG",
    "SFBGConfig",
]
