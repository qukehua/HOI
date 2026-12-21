"""Mandatory object-to-human postprocessing on generated SMPL arm rotations."""
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree

from ..geometry import SMPL_PARENTS, matrix_to_rotation6d, rotation6d_to_matrix
from ..mesh_geometry import load_mesh_asset
from .body import split_human
from .metrics import OMOMO_JOINTS

LOCK_METRES = 0.03
LOCK_METHOD = "first_contact_arm_ik_3cm_v1"


def lock_prediction(values, batch, geometry, stats=None):
    """Finalize one 101 window, using only the generated pose and observed object."""
    if geometry is None:
        raise ValueError("Object-to-human decoding requires body geometry for hand locking")
    vertices, _ = load_mesh_asset(batch["object_mesh_path"][0])
    human, info = lock_hands(values["human"], values["object"], vertices * float(batch["object_mesh_scale"][0]),
                             batch["gender"], geometry)
    if stats is not None:
        stats.update(info)
    return {**values, "human": human}


def _perpendicular(unit, hint):
    projected = hint - (hint * unit).sum(-1, keepdim=True) * unit
    axis = F.one_hot(unit.abs().argmin(-1), 3).to(unit.dtype)
    fallback = torch.linalg.cross(unit, axis)
    return F.normalize(torch.where(projected.norm(dim=-1, keepdim=True) > 1e-8, projected, fallback), dim=-1)


def _swing(source, target):
    """Shortest rotation from source to target, with a stable antiparallel case."""
    u = F.normalize(source, dim=-1)
    bisector = u + F.normalize(target, dim=-1)
    b = torch.where(bisector.norm(dim=-1, keepdim=True) > 1e-8,
                    F.normalize(bisector, dim=-1), _perpendicular(u, u))
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    return (eye - 2 * b[..., :, None] * b[..., None, :]) @ (eye - 2 * u[..., :, None] * u[..., None, :])


def _solve_arm(shoulder, elbow, hand, goal):
    # The wrist keeps its local rotation. Treat elbow to middle1 as a rigid segment.
    upper, lower = elbow - shoulder, hand - elbow
    a, b = (x.norm(dim=-1, keepdim=True) for x in (upper, lower))
    delta = goal - shoulder
    distance = delta.norm(dim=-1, keepdim=True)
    direction = F.normalize(torch.where(distance > 1e-8, delta, upper), dim=-1)
    radius = distance.clamp(min=(a - b).abs().clamp_min(1e-8), max=a + b)
    along = (radius.square() + a.square() - b.square()) / (2 * radius)
    height = (a.square() - along.square()).clamp_min(0).sqrt()
    new_upper = direction * along + _perpendicular(direction, upper) * height
    new_lower = direction * radius - new_upper
    return _swing(upper, new_upper), _swing(lower, new_lower), (distance - radius).abs() > 1e-6


@torch.no_grad()
def lock_hands(human, obj, vertices, gender, geometry):
    """Follow each predicted hand's first <3 cm grasp until the end of this window.

    Inputs are unpadded native-scene predictions [T,D], the observed object [T,9]
    and its scaled local mesh. No reference human or contact labels are used.
    """
    if len(human) == 0 or obj.shape != (len(human), 9):
        raise ValueError("Hand locking requires matching unpadded human and object windows")
    joints = geometry(human[None], gender)[1][0].double()
    hands = joints[:, list(OMOMO_JOINTS[-2:])]
    rotation = rotation6d_to_matrix(obj[:, 3:].double())
    local = (hands - obj[:, None, :3]) @ rotation
    hits = cKDTree(vertices).query(local.cpu().numpy())[0] < LOCK_METRES
    first = [int(column.argmax()) if column.any() else -1 for column in hits.T]
    stats = dict(first_frame=first, locked_hand_frames=0, unreachable_hand_frames=0)
    if max(first) < 0:
        return human, stats
    beta, pose, trans = split_human(human, geometry.dataset)
    pose = pose.clone()
    rotations = rotation6d_to_matrix(pose[:, :22].double())
    world = [rotations[:, 0]]
    for j, parent in enumerate(SMPL_PARENTS[1:], 1):
        world.append(world[parent] @ rotations[:, j])
    for side, start in enumerate(first):
        if start < 0 or start + 1 >= len(human):
            continue
        frames = slice(start + 1, None)
        shoulder, elbow = 16 + side, 18 + side
        goal = (rotation[frames] @ local[start, side]) + obj[frames, :3]
        ds, de, clipped = _solve_arm(joints[frames, shoulder], joints[frames, elbow],
                                     hands[frames, side], goal)
        parent = world[SMPL_PARENTS[shoulder]][frames]
        gs = ds @ world[shoulder][frames]
        ge = de @ world[elbow][frames]
        pose[frames, shoulder] = matrix_to_rotation6d(parent.transpose(-1, -2) @ gs)
        pose[frames, elbow] = matrix_to_rotation6d(gs.transpose(-1, -2) @ ge)
        stats["locked_hand_frames"] += len(goal)
        stats["unreachable_hand_frames"] += int(clipped.sum())
    return torch.cat((beta, pose.flatten(1), trans), -1), stats
