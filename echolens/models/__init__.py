from echolens.models.r2plus1d import EchoNetR2Plus1D
from echolens.models.cnn_rnn import EchoNetCNNGRU


def build_model(name: str = "r2plus1d", pretrained: bool = True, **kwargs):
    """
    Factory function to instantiate a model by name.

    Args:
        name: Model architecture — "r2plus1d" or "cnn_gru"
        pretrained: Use ImageNet/Kinetics pretrained weights
        **kwargs: Additional model-specific arguments

    Returns:
        nn.Module
    """
    models = {
        "r2plus1d": EchoNetR2Plus1D,
        "cnn_gru": EchoNetCNNGRU,
    }
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(models.keys())}")
    return models[name](pretrained=pretrained, **kwargs)
