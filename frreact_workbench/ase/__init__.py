"""3D multiscale active-learning segmentation for FRReact.

The package deliberately separates:
  * GPU feature extraction (optional CuPy backend);
  * CPU Random Forest classification (scikit-learn);
  * sparse annotations and spatial validation splits;
  * active-learning query generation;
  * chunked prediction and model persistence.

No class in this package assigns a mineral name or a physical property from
grayscale.  Labels remain algorithmic candidates until independent evidence is
registered.
"""
from .features import FeatureConfig, FEATURE_DEFAULT_SIGMAS_M, extract_features
from .annotations import Annotation, AnnotationStore, spatial_split
from .rf import RFModel, train_random_forest
from .gpu import cupy_status

__all__ = [
    "FeatureConfig", "FEATURE_DEFAULT_SIGMAS_M", "extract_features",
    "Annotation", "AnnotationStore", "spatial_split",
    "RFModel", "train_random_forest", "cupy_status",
]
