"""Exact PyTorch rebuild of Baballonia's per-user eye model + capture loading helpers.

Model contract (taken from the tuned_temporal_eye_tracking_*.onnx files Baballonia's built-in
trainer writes):
  input  'input'  [N, 8, 128, 128] float32; channels interleaved: even = left eye t0..t3, odd = right
  output 'output' [N, 6] = left(pitch, yaw, lid) ++ right(pitch, yaw, lid), each sigmoid
  pitch/yaw are normalized as (degrees + 45) / 90.
"""
import glob, json, os, sys
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

GOOD = 1 << 30
GAZE = 1 << 0
WIDTHS = (28, 42, 63, 94, 141, 212)
# .NET ApplicationData folder: %APPDATA% on Windows, $XDG_CONFIG_HOME or ~/.config on Linux
BABBLE_DIR = os.path.join(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME")
                          or os.path.expanduser("~/.config"), "ProjectBabble")
MODELS_DIR = os.path.join(BABBLE_DIR, "Models")
CAPTURE_DIR = os.path.join(BABBLE_DIR, "ModelData")
SETTINGS = os.path.join(BABBLE_DIR, "ApplicationData", "LocalSettings.json")


class EyeTower(nn.Module):
    def __init__(self, out=3):
        super().__init__()
        c = (4,) + WIDTHS
        for i in range(6):
            setattr(self, f"conv{i+1}", nn.Conv2d(c[i], c[i + 1], 3, 1, 1))
        self.fc = nn.Linear(WIDTHS[-1], out)

    def forward(self, x):
        for i in range(1, 6):
            x = F.max_pool2d(F.relu(getattr(self, f"conv{i}")(x)), 2)
        x = F.relu(self.conv6(x))
        x = F.max_pool2d(x, kernel_size=4)  # 4x4 -> 1x1 global max, same as the ONNX graph
        return torch.sigmoid(self.fc(torch.flatten(x, 1)))


class BabbleEyeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = EyeTower()
        self.right = EyeTower()
        self.register_buffer("li", torch.tensor([0, 2, 4, 6]), persistent=False)
        self.register_buffer("ri", torch.tensor([1, 3, 5, 7]), persistent=False)

    def forward(self, x):
        l = self.left(torch.index_select(x, 1, self.li))
        r = self.right(torch.index_select(x, 1, self.ri))
        return torch.cat([l, r], dim=-1)


class UnsupportedModel(Exception):
    pass


def load_from_onnx(path):
    """Load weights from a Baballonia eye model; raises UnsupportedModel if the layout differs."""
    import onnx
    from onnx import numpy_helper
    m = BabbleEyeModel()
    g = onnx.load(path).graph
    sd = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in g.initializer}
    want = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    got = {k: tuple(v.shape) for k, v in sd.items()}
    if want != got:
        raise UnsupportedModel(
            f"{os.path.basename(path)} is not the model layout this tool supports.\n"
            f"  expected layers: {sorted(want)[:4]}...  found: {sorted(got)[:4]}...\n"
            "  This usually means your Baballonia version uses a different eye-model design.")
    m.load_state_dict(sd)
    return m


def export_onnx(model, path):
    model = model.cpu().eval()
    torch.onnx.export(model, torch.randn(1, 8, 128, 128), path, export_params=True, opset_version=15,
                      do_constant_folding=True, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}, dynamo=False)


def current_model():
    """The eye model Baballonia is set to use; falls back to the newest tuned model on disk."""
    try:
        with open(SETTINGS, encoding="utf-8-sig") as f:
            p = json.load(f).get("EyeHome_EyeModel")
        if p and os.path.exists(p):
            return os.path.normpath(p)
    except Exception:
        pass
    found = sorted(glob.glob(os.path.join(MODELS_DIR, "tuned_temporal_eye_tracking_2*.onnx")))
    return found[-1] if found else None


def _prep(jpeg):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img.shape != (128, 128):
        img = cv2.resize(img, (128, 128))
    return cv2.equalizeHist(img)  # same preprocessing as Babble's trainer


def load_bin(path, cache_dir):
    """Returns dict: L,R uint8 [M,128,128] images; hist [N,4] indices (t0,t-1,t-2,t-3);
    labels float32 [N,16]; state int64 [N]."""
    from babble_capture import read_capture_file
    frames = read_capture_file(path, cache_dir=cache_dir)
    L, R, ids, labels, states, hist = [], [], {}, [], [], []

    def idx(fr):
        k = id(fr[1])
        if k not in ids:
            ids[k] = len(L)
            L.append(_prep(fr[1])); R.append(_prep(fr[2]))
        return ids[k]

    for fr in frames:
        prev = fr[4]
        if prev[0] is None:
            continue
        hist.append([idx(fr), idx(prev[2]), idx(prev[1]), idx(prev[0])])
        labels.append(fr[0][:16])
        states.append(int(fr[0][16]))  # keep integer: float32 would drop the GAZE bit
    return dict(L=np.stack(L), R=np.stack(R), hist=np.array(hist, np.int64),
                labels=np.array(labels, np.float32), state=np.array(states, np.int64))
