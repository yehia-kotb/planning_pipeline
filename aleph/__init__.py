
# Silence scipy's ConstantInputWarning (projects where every task has the same target
# give an undefined Spearman, which we already record as NaN) and numpy empty-slice noise.
import warnings as _w
try:
    from scipy.stats import ConstantInputWarning as _CIW
    _w.filterwarnings("ignore", category=_CIW)
except Exception:
    pass
_w.filterwarnings("ignore", message="Mean of empty slice")
_w.filterwarnings("ignore", message="invalid value encountered")
