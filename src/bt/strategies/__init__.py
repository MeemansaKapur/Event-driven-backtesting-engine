from .ma_cross import MovingAverageCross
from .mean_reversion import MeanReversion
from .momentum import CrossSectionalMomentum

STRATEGIES = {
    "MovingAverageCross": MovingAverageCross,
    "CrossSectionalMomentum": CrossSectionalMomentum,
    "MeanReversion": MeanReversion,
}

__all__ = ["MovingAverageCross", "CrossSectionalMomentum", "MeanReversion", "STRATEGIES"]
