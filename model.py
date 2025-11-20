import torchvision 
import torchvision.models as models
import torch.nn as nn
import torch

def MNASNet_0_5(classes: int, weights: str):
    """
    Load a pre-trained MNASNet model with the given number of classes and weights.

    Args:
        classes (int): The number of classes to classify.
        weights (str): The path to the pre-trained weights.

    Returns:
        A tuple containing the pre-trained model and the transforms used to load the weights.
    """
    mnas_model = models.mnasnet0_5(weights=None)

    in_features_mnas = mnas_model.classifier[1].in_features

    mnas_model.classifier = nn.Sequential(
        nn.Linear(in_features=in_features_mnas, out_features=classes)
    )

    mnas_weight_pt = torch.load(weights, map_location='cpu')
    mnas_model.load_state_dict(mnas_weight_pt)

    transforms = mnas_weight_pt.transforms()

    mnas_model.eval()

    return mnas_model, transforms
