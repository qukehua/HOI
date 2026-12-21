"""Raw captions and native motion, without loading the diffusion branch's CLIP cache."""
import torch

from .native_data import ParametricDataset, load_record

__all__ = ["MotionDataset", "load_record"]


class MotionDataset(ParametricDataset):
    def __init__(self, manifest, split, dataset, support_hash, window=120, stride=None,
                 include_geometry=True, contact_support=None, body_models=None):
        super().__init__(manifest, split, dataset, support_hash, window, stride,
                         text_condition=False, include_geometry=include_geometry,
                         contact_support=contact_support, body_models=body_models)
        self.hand_contacts = None

    @torch.no_grad()
    def prepare_hand_contacts(self, geometry, device):
        """Cache per-hand GT labels once per sequence for VQ supervision only."""
        from scipy.spatial import cKDTree
        from ..mesh_geometry import load_mesh_asset
        from .metrics import rotation_matrices
        meshes, labels = {}, []
        for entry, record in zip(self.records, self.loaded):
            key = (entry["object_mesh_path"], entry["object_mesh_scale"])
            if key not in meshes:
                meshes[key] = cKDTree(load_mesh_asset(key[0])[0] * key[1])
            h = torch.as_tensor(record["human_params"], dtype=torch.float32, device=device)
            gender = torch.tensor([int(str(record["gender"]) == "male")], device=device)
            joints = geometry.scene_body_joints(h[None], gender, include_hands=True)
            obj = record["object"]
            local = (joints[0, :, -2:].cpu().double().numpy() - obj[:, None, :3]) @ rotation_matrices(obj)
            labels.append(torch.from_numpy(meshes[key].query(local)[0] < .05))
        self.hand_contacts = labels

    def __getitem__(self, index):
        result = super().__getitem__(index)
        record_index, start, end = self.windows[index]
        if self.hand_contacts is not None:
            result["hand_contact"] = torch.zeros(self.window, 2, dtype=torch.bool)
            result["hand_contact"][:end-start] = self.hand_contacts[record_index][start:end]
        entry = self.records[record_index]
        captions = [v["text"] for v in entry.get("text_variants", []) if v.get("text", "").strip()]
        if not captions:
            captions = [entry.get("text", "")]
        selected = int(torch.randint(len(captions), ())) if self.split == "train" else 0
        result["text"] = captions[selected]
        result["contact"] = result.pop("contact_offset")
        result.pop("text_features")
        result.pop("text_available")
        return result
