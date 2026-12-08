"""Anchor-gated registration of the input to the proxy."""
from itertools import combinations

import numpy as np
import open3d as o3d
import torch
from igraph import Graph
from scipy.spatial import cKDTree

from third_party.fcgf import extract_features

SVD_BATCH = 64


def register(source, target, source_ids, target_ids, fcgf, config, initial_pose=None):
    """Estimate the rigid transform from `source` to `target` (both (N, 3)) and its score.

    `source_ids` and `target_ids` index the paired anchors. Without an initial pose, hypotheses come from the
    maximal cliques of the compatibility graph (MAC); otherwise only `initial_pose` is refined.
    Returns (None, -inf) if there is no hypothesis.
    """
    device = next(fcgf.parameters()).device

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    target = _match_radius(target, source)
    source_anchors, target_anchors = source[source_ids], target[target_ids]
    source_keypoints, source_features = extract_features(fcgf, source, config["voxel_size"])
    target_keypoints, target_features = extract_features(fcgf, target, config["voxel_size"])

    gate = config["gate_radius"] * np.linalg.norm(np.ptp(target_keypoints, axis=0))
    matches = match_keypoints(
        source_keypoints, source_features, target_keypoints, target_features, source_anchors, target_anchors, gate)
    if len(matches) < 3:
        return None, -np.inf
    src, tgt = tensor(source_keypoints[matches[:, 0]]), tensor(target_keypoints[matches[:, 1]])
    src_anchors, tgt_anchors = tensor(source_anchors), tensor(target_anchors)
    tolerance = config["anchor_tolerance"] * np.linalg.norm(np.ptp(target, axis=0))
    threshold = config["inlier_threshold"]

    def score(poses):
        match_error = torch.linalg.vector_norm(transform(poses, src) - tgt, dim=-1)
        anchor_error = torch.linalg.vector_norm(transform(poses, src_anchors) - tgt_anchors, dim=-1)
        match_term = torch.clamp(1 - match_error / threshold, min=0).mean(1)
        anchor_term = (1 / (1 + (anchor_error / tolerance) ** 2)).mean(1)
        return match_term + config["anchor_weight"] * anchor_term

    if initial_pose is None:
        hypotheses = pose_hypotheses(src, tgt, threshold)
    else:
        hypotheses = [tensor(initial_pose)[None]]
    best, best_score = None, -np.inf
    for poses in hypotheses:
        scores = score(poses)
        index = int(scores.argmax())
        if float(scores[index]) > best_score:
            best, best_score = poses[index], float(scores[index])
    if best is None:
        return None, -np.inf

    # Each refinement is kept only if it does not lower the score.
    for refine in (lambda pose: refine_with_matches(pose, src, tgt, threshold, config["refine_iterations"]),
                   lambda pose: tensor(refine_with_icp(pose, source, target, threshold))):
        refined = refine(best)
        refined_score = float(score(refined[None])[0])
        if refined_score >= best_score:
            best, best_score = refined, refined_score
    return best.cpu().numpy().astype(np.float64), best_score


def _match_radius(points, reference):
    """Scale `points` about their centroid to the radius of `reference`."""
    center = points.mean(0)
    radius = np.linalg.norm(points - center, axis=1).max()
    reference_radius = np.linalg.norm(reference - reference.mean(0), axis=1).max()
    return (points - center) * (reference_radius / radius) + center


def match_keypoints(source, source_features, target, target_features, source_anchors, target_anchors, gate):
    """Match each source keypoint inside the gate of its nearest anchor; returns index pairs (M, 2)."""
    nearest_anchor = cKDTree(source_anchors).query(source)[1]
    gates = cKDTree(target).query_ball_point(target_anchors, gate)
    matches = []
    for i, anchor in enumerate(nearest_anchor):
        candidates = gates[anchor]
        if candidates:
            matches.append((i, candidates[int(np.argmax(target_features[candidates] @ source_features[i]))]))
    return np.array(matches, dtype=np.int64).reshape(-1, 2)


def transform(poses, points):
    """Apply poses (B, 4, 4) to points (N, 3); returns (B, N, 3)."""
    return torch.einsum("bij,nj->bni", poses[:, :3, :3], points) + poses[:, None, :3, 3]


def pose_hypotheses(src, tgt, threshold):
    """Pose hypotheses from maximal cliques, following MAC (Zhang et al., CVPR 2023); yields batches of poses."""
    src_distances = ((src[:, None] - src[None]) ** 2).sum(-1) ** 0.5
    tgt_distances = ((tgt[:, None] - tgt[None]) ** 2).sum(-1) ** 0.5
    compatibility = torch.clamp(1 - (src_distances - tgt_distances).abs() ** 2 / threshold ** 2, min=0)
    compatibility.fill_diagonal_(0)
    compatibility[compatibility < 0.99] = 0
    compatibility = (compatibility @ compatibility * compatibility).cpu().numpy()   # second-order graph

    graph = Graph.Adjacency((compatibility > 0).tolist())
    graph.to_undirected()
    cliques = graph.maximal_cliques(min=3)

    # Each match keeps only its heaviest clique.
    best_clique = [-1] * len(src)
    best_weight = np.zeros(len(src))
    for index, clique in enumerate(cliques):
        weight = 0.0
        for i, j in combinations(clique, 2):
            weight += float(compatibility[i, j])
        for node in clique:
            if weight > best_weight[node]:
                best_weight[node], best_clique[node] = weight, index

    by_size = {}
    for index in set(best_clique):
        if index >= 0:
            by_size.setdefault(len(cliques[index]), []).append(list(cliques[index]))
    for _, group in sorted(by_size.items()):
        for start in range(0, len(group), SVD_BATCH):
            nodes = torch.tensor(group[start:start + SVD_BATCH], device=src.device)
            yield solve_pose(src[nodes], tgt[nodes])


def solve_pose(A, B, weights=None):
    """Weighted least-squares rigid transforms from A to B, both (B, N, 3); returns (B, 4, 4)."""
    if weights is None:
        weights = torch.ones_like(A[:, :, 0])
    total = weights.sum(1, keepdim=True)[:, :, None] + 1e-6
    center_A = (A * weights[:, :, None]).sum(1, keepdim=True) / total
    center_B = (B * weights[:, :, None]).sum(1, keepdim=True) / total
    H = (A - center_A).permute(0, 2, 1) @ torch.diag_embed(weights) @ (B - center_B)
    U, _, V = (x.to(A.device) for x in torch.svd(H.cpu()))
    sign = torch.eye(3, device=A.device).repeat(len(A), 1, 1)
    sign[:, 2, 2] = torch.det(V @ U.permute(0, 2, 1))

    pose = torch.eye(4, device=A.device).repeat(len(A), 1, 1)
    pose[:, :3, :3] = V @ sign @ U.permute(0, 2, 1)
    pose[:, :3, 3:] = center_B.permute(0, 2, 1) - pose[:, :3, :3] @ center_A.permute(0, 2, 1)
    return pose


def refine_with_matches(pose, src, tgt, threshold, iterations):
    """Re-estimate the pose from its inlier matches while the number of inliers grows."""
    num_inliers = 0
    for _ in range(iterations):
        error = torch.linalg.vector_norm(transform(pose[None], src)[0] - tgt, dim=-1)
        inliers = error < threshold
        if inliers.sum() <= num_inliers:
            break
        num_inliers = inliers.sum()
        weights = 1 / (1 + (error[inliers] / threshold) ** 2)
        pose = solve_pose(src[inliers][None], tgt[inliers][None], weights[None])[0]
    return pose


def refine_with_icp(pose, source, target, threshold):
    def cloud(points):
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))

    result = o3d.pipelines.registration.registration_icp(
        cloud(source), cloud(target), threshold, pose.cpu().numpy().astype(np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    return np.array(result.transformation)
