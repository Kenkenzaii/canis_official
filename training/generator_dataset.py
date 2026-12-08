"""SS latents with one conditioning image each, for the TRELLIS trainer.

`roots` lists index files of prepare_generator_data.py, comma-separated. The image of a sample is drawn from the
point-cloud images with probability `p_pc` when the object has them, otherwise from the mesh images.
"""
import io
import json
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from trellis.datasets.sparse_structure_latent import SparseStructureLatentVisMixin


class NpzImageConditionedSSLatent(SparseStructureLatentVisMixin, Dataset):
    def __init__(self, roots, *, image_size=518, p_pc=0.5, **kwargs):
        self.normalization = None
        self.value_range = (0, 1)
        self.image_size, self.p_pc = image_size, p_pc
        super().__init__(**kwargs)
        self.files = []
        for index in roots.split(","):
            for line in open(index):
                row = json.loads(line)
                self.files += [row["npz"]] * row.get("repeat", 1)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        item = np.load(self.files[i], allow_pickle=True)
        images = item["pc_images"] if "pc_images" in item and random.random() < self.p_pc else item["images"]
        return {"x_0": torch.tensor(item["latent"]).float(), "cond": self.decode(random.choice(images))}

    def decode(self, data):
        image = Image.open(io.BytesIO(np.asarray(data, dtype=np.uint8).tobytes())).convert("RGB")
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        return torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255
