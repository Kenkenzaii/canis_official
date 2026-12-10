"""Load a mesh (.glb) or a point cloud (.ply, .pcd) and normalize it to the unit sphere."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import open3d as o3d
import pytorch3d.io.experimental_gltf_io as gltf
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from pytorch3d.io import IO
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.renderer import TexturesUV, TexturesVertex
from pytorch3d.structures import Meshes
from pytorch3d.transforms import Transform3d

GRAY = 0.7


@dataclass
class Shape:
    points: np.ndarray          # (N, 3), normalized
    normals: np.ndarray         # (N, 3)
    colors: np.ndarray | None   # (N, 3) in [0, 1]
    mesh: Meshes | None         # None for point clouds
    center: np.ndarray          # normalized = (input - center) / scale
    scale: float


def load_shape(path, config, seed=0, rotation=None):
    """`rotation` (3x3) optionally rotates the input about its centroid before normalization."""
    suffix = Path(path).suffix.lower()
    if suffix == ".glb":
        return _load_mesh(path, config, seed, np.eye(3) if rotation is None else rotation)
    if suffix in (".ply", ".pcd"):
        return _load_point_cloud(path, rotation)
    raise ValueError(f"Unsupported format {suffix!r}: expected .glb, .ply or .pcd")


def _load_point_cloud(path, rotation=None):
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)
    if len(points) < 3:
        raise ValueError(f"No valid points in {path}")
    center = points.mean(0)
    if rotation is not None:
        points = (points - center) @ np.asarray(rotation, dtype=points.dtype).T + center
    scale = float(np.linalg.norm(points - center, axis=1).max())
    cloud.points = o3d.utility.Vector3dVector(((points - center) / scale).astype(np.float32))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(min(30, len(points))))
    colors = np.clip(np.asarray(cloud.colors), 0.0, 1.0) if cloud.has_colors() else None
    return Shape(np.asarray(cloud.points), np.asarray(cloud.normals), colors, None, center, scale)


def _load_mesh(path, config, seed, rotation):
    mesh = _resize_textures(_read_glb(path), config["texture_size"])
    vertices = mesh.verts_list()[0]
    pivot = torch.as_tensor(vertices.numpy().astype(np.float64).mean(0), dtype=vertices.dtype)
    vertices = (vertices - pivot) @ torch.as_tensor(rotation, dtype=vertices.dtype).T + pivot
    rotated = Meshes(verts=[vertices], faces=mesh.faces_list(), textures=mesh.textures)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        points, normals, colors = sample_points_from_meshes(
            rotated, config["surface_points"], return_normals=True, return_textures=True)

    center = points[0].mean(0)
    scale = torch.linalg.vector_norm(vertices - center, dim=1).max()
    mesh = Meshes(verts=[(vertices - center) / scale], faces=mesh.faces_list(), textures=mesh.textures)
    return Shape(
        points=((points - center) / scale)[0].numpy().astype(np.float64),
        normals=normals[0].numpy(),
        colors=np.clip(colors[0, :, :3].numpy().astype(np.float64), 0.0, 1.0),
        mesh=mesh,
        center=center.numpy(),
        scale=float(scale))


def _resize_textures(mesh, max_size):
    textures = mesh.textures
    if not isinstance(textures, TexturesUV):
        return mesh
    maps = textures.maps_padded()
    height, width = maps.shape[1:3]
    if max(height, width) <= max_size:
        return mesh
    ratio = max_size / max(height, width)
    size = (max(1, round(height * ratio)), max(1, round(width * ratio)))
    maps = F.interpolate(maps.permute(0, 3, 1, 2), size=size, mode="bilinear", align_corners=False)
    textures = TexturesUV(
        maps=maps.permute(0, 2, 3, 1),
        faces_uvs=textures.faces_uvs_padded(),
        verts_uvs=textures.verts_uvs_padded(),
        maps_ids=textures.maps_ids_padded(),
        padding_mode=textures.padding_mode,
        align_corners=textures.align_corners,
        sampling_mode=textures.sampling_mode)
    return Meshes(verts=mesh.verts_list(), faces=mesh.faces_list(), textures=textures)


# GLB reader: PyTorch3D, extended for node matrices, vertex colors, untextured materials and more image formats.
_default_node_transform = gltf._make_node_transform


def _read_glb(path):
    try:
        io = IO()
        io.register_meshes_format(gltf.MeshGlbFormat())
        with patch.object(gltf, "_make_node_transform", _node_transform), \
                patch.multiple(gltf._GLTFLoader, get_texture_for_mesh=_texture, _access_image=_image):
            mesh = io.load_mesh(path, include_textures=True, device="cpu")
    except Exception:
        mesh = _read_glb_trimesh(path)
    if mesh.textures is None:
        mesh.textures = TexturesVertex(torch.full_like(mesh.verts_padded(), GRAY))
    return mesh


def _read_glb_trimesh(path):
    """Fallback reader that bakes materials into vertex colors."""
    geometry = trimesh.load(path, process=False, maintain_order=True)
    if isinstance(geometry, trimesh.Scene):
        geometry = geometry.to_geometry()
    visual = geometry.visual
    if hasattr(visual, "to_color"):
        visual = visual.to_color()
    colors = np.asarray(visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
    return Meshes(
        verts=[torch.as_tensor(np.asarray(geometry.vertices), dtype=torch.float32)],
        faces=[torch.as_tensor(np.asarray(geometry.faces), dtype=torch.long)],
        textures=TexturesVertex(torch.as_tensor(colors)[None]))


def _node_transform(node):
    if "matrix" in node:  # glTF is column-major, Transform3d expects row vectors
        return Transform3d(matrix=torch.tensor(node["matrix"], dtype=torch.float32).reshape(4, 4))
    return _default_node_transform(node)


def _texture(loader, primitive, indices):
    attributes = primitive.get("attributes", {})
    if "COLOR_0" in attributes:
        raw = loader._access_data(attributes["COLOR_0"])
        colors = raw.astype(np.float32)
        if np.issubdtype(raw.dtype, np.integer):
            colors /= np.iinfo(raw.dtype).max
        if colors.shape[1] == 4 and not np.allclose(colors[:, 3], 1):
            raise ValueError("Transparent vertex colors are not supported")
        return TexturesVertex([torch.from_numpy(colors[:, :3].copy())])

    data = loader._json_data
    material = data["materials"][primitive["material"]] if primitive.get("material") is not None else {}
    material = material.get("pbrMetallicRoughness", {})
    if "baseColorTexture" in material:
        info = material["baseColorTexture"]
        uv = loader._get_primitive_attribute(attributes, f"TEXCOORD_{info.get('texCoord', 0)}", np.float32)
        uv = torch.from_numpy(uv.copy())
        uv[:, 1] = 1 - uv[:, 1]
        image = loader._get_texture_map_image(data["textures"][info["index"]]["source"])
    else:
        color = torch.tensor(material.get("baseColorFactor", [GRAY] * 3)[:3], dtype=torch.float32)
        image = color.expand(2, 2, 3).clone()
        uv = torch.zeros((int(indices.max()) + 1, 2))
    # Texture packing needs at least two pixels per side.
    image = image.repeat(2 if image.shape[0] == 1 else 1, 2 if image.shape[1] == 1 else 1, 1)
    return TexturesUV(maps=[image], faces_uvs=[indices], verts_uvs=[uv])


def _image(loader, index):
    view = loader._buffer_views[loader._json_data["images"][index]["bufferView"]]
    start = view.get("byteOffset", 0)
    data = loader.get_binary_data(view["buffer"])[start:start + view["byteLength"]]
    with Image.open(BytesIO(data.tobytes())) as image:
        return np.array(image.convert("RGB"), dtype=np.float32) / 255.0
