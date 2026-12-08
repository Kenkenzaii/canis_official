import json

from safetensors.torch import load_file

from .sparse_structure_flow import SparseStructureFlowModel
from .sparse_structure_vae import SparseStructureDecoder, SparseStructureEncoder
from .structured_latent_flow import SLatFlowModel
from .structured_latent_vae import SLatMeshDecoder

MODELS = {model.__name__: model for model in (
    SparseStructureEncoder, SparseStructureDecoder, SparseStructureFlowModel, SLatFlowModel, SLatMeshDecoder)}


def from_pretrained(path):
    """Load a model from `{path}.json` (config) and `{path}.safetensors` (weights)."""
    with open(f"{path}.json") as f:
        config = json.load(f)
    model = MODELS[config["name"]](**config["args"])
    model.load_state_dict(load_file(f"{path}.safetensors"))
    return model
