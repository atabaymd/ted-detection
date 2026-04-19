# Lazy imports — visualization requires seaborn/matplotlib which may not be bundled
def plot_roc_curve(*args, **kwargs):
    from .visualization import plot_roc_curve as _f
    return _f(*args, **kwargs)

def plot_training_history(*args, **kwargs):
    from .visualization import plot_training_history as _f
    return _f(*args, **kwargs)

def plot_confusion_matrix_multi(*args, **kwargs):
    from .visualization import plot_confusion_matrix_multi as _f
    return _f(*args, **kwargs)

__all__ = ["plot_roc_curve", "plot_training_history", "plot_confusion_matrix_multi"]
