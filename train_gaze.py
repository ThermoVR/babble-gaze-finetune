r"""Fine-tune your Baballonia eye-tracking model on ALL your calibration captures.

- Starts from the eye model Baballonia is currently using (or --base).
- Trains gaze (pitch/yaw) on every gaze-labelled capture in archive\ plus the live ModelData folder,
  oversampling rare gaze angles (edges/corners).
- Keeps the eyelid output unchanged by distilling it from the original model.
- Holds out blocks of every capture and reports gaze error (degrees) for the original vs. new model.
- Exports with the identical I/O contract and copies it into Baballonia's Models folder as
  tuned_temporal_eye_tracking_CUSTOM-multisession_<timestamp>.onnx. Your settings are not changed.
"""
import argparse, glob, hashlib, json, os, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from babble_model import (GOOD, GAZE, MODELS_DIR, CAPTURE_DIR, UnsupportedModel, load_from_onnx,
                          export_onnx, current_model, load_bin)

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("inputs", nargs="*", help="capture folders or .bin files (default: archive\\* + live ModelData)")
p.add_argument("--base", help="ONNX model to start from (default: the one Baballonia is using)")
p.add_argument("--steps", type=int, help="training steps (default 8000 on GPU, 2500 on CPU)")
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--edge-alpha", type=float, default=0.6, help="0 = no rebalancing, 1 = flat over gaze angles")
p.add_argument("--lid-weight", type=float, default=1.0)
p.add_argument("--no-install", action="store_true", help="don't copy the result into Baballonia's Models folder")
p.add_argument("--cpu", action="store_true", help="force CPU even if an NVIDIA GPU is available")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)

dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
steps = args.steps or (8000 if dev.type == "cuda" else 2500)
print(f"device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU (slow; an NVIDIA GPU is much faster)'}")


def die(msg):
    print("\nERROR: " + msg); sys.exit(1)


# ---------------- base model ----------------
base_path = args.base or current_model()
if not base_path:
    die(f"No eye model found in {MODELS_DIR}. Run a calibration in Baballonia first.")
print("base model:", base_path)
try:
    teacher = load_from_onnx(base_path).to(dev).eval()
    model = load_from_onnx(base_path).to(dev)
except UnsupportedModel as e:
    die(str(e))

# ---------------- data ----------------
inputs = args.inputs or sorted(glob.glob(os.path.join(HERE, "archive", "*"))) + [CAPTURE_DIR]
bins = []
for a in inputs:
    bins += sorted(glob.glob(os.path.join(a, "*.bin"))) if os.path.isdir(a) else [a]
seen, files = set(), []
for b in bins:
    if os.path.basename(b).lower() == "user_cal.bin":  # = gaze.bin + blink.bin; skip the duplicate
        continue
    with open(b, "rb") as f:
        h = hashlib.sha1(f.read()).hexdigest()
    if h not in seen:
        seen.add(h); files.append((b, h))
if not files:
    die("No capture .bin files found. Calibrate in Baballonia, then run backup_captures (.bat on Windows, .sh on Linux).")
days = {time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(b))) for b, _ in files}
print(f"captures from {len(days)} different day(s): {', '.join(sorted(days))}")
if len(days) < 2:
    print("  NOTE: all captures look like one calibration session. The biggest gains come from combining\n"
          "  several sessions; run backup_captures after each future calibration and retrain.")

cache_dir = os.path.join(HERE, "cache"); os.makedirs(cache_dir, exist_ok=True)
Ls, Rs, H, Y, S, src, isval, names, off = [], [], [], [], [], [], [], [], 0
for fi, (b, h) in enumerate(files):
    cp = os.path.join(cache_dir, h + "_v2.npz")
    if os.path.exists(cp):
        d = dict(np.load(cp))
    else:
        print("decoding", b, flush=True)
        d = load_bin(b, cache_dir); np.savez(cp, **d)
    n = len(d["hist"])
    names.append(os.path.relpath(b, HERE) if b.startswith(HERE) else b)
    print(f"  {names[-1]}: {n} samples", flush=True)
    Ls.append(d["L"]); Rs.append(d["R"]); H.append(d["hist"] + off); Y.append(d["labels"]); S.append(d["state"])
    off += len(d["L"])
    src.append(np.full(n, fi)); isval.append((np.arange(n) // 300) % 7 == 3)  # 1 in 7 blocks held out
L = torch.from_numpy(np.concatenate(Ls)).to(dev)
R = torch.from_numpy(np.concatenate(Rs)).to(dev)
H = torch.from_numpy(np.concatenate(H)).to(dev)
Y = np.concatenate(Y); state = np.concatenate(S); src = np.concatenate(src); isval = np.concatenate(isval)
good = (state & GOOD) > 0
gaze = good & ((state & GAZE) > 0)
G = torch.from_numpy(np.clip((Y[:, [5, 6, 7, 8]] + 45) / 90, 0, 1)).float().to(dev)
gmask = torch.from_numpy(gaze).to(dev)
tr_idx = np.where(good & ~isval)[0]; va_idx = np.where(gaze & isval)[0]
print(f"train samples {len(tr_idx)} (gaze {int((gaze & ~isval).sum())}), validation gaze samples {len(va_idx)}")
if (gaze & ~isval).sum() < 1000 or len(va_idx) < 100:
    die("Too few gaze-labelled samples to fine-tune safely. Do a full calibration first.")

# sampling weights: flatten the distribution over 5-degree gaze cells so edges/corners get more draws
deg = (Y[:, [5, 6]] + Y[:, [7, 8]]) / 2
cell = np.floor(np.clip(deg, -45, 44.9) / 5).astype(int)
key = (cell[:, 0] + 9) * 18 + (cell[:, 1] + 9)
cnt = np.bincount(key[tr_idx][gaze[tr_idx]], minlength=18 * 18).astype(float)
w = np.where(gaze[tr_idx], 1.0 / np.maximum(cnt[key[tr_idx]], 1) ** args.edge_alpha, 0.0)
w[~gaze[tr_idx]] = np.median(w[gaze[tr_idx]]) * 0.3  # non-gaze frames only teach the eyelid output
w = np.minimum(w, np.percentile(w[gaze[tr_idx]], 99))
w_t = torch.from_numpy(w / w.sum()).to(dev)
tr_t = torch.from_numpy(tr_idx).to(dev)


def batch_x(idx):
    h = H[idx]
    x = torch.empty((len(idx), 8, 128, 128), device=dev)
    x[:, 0::2] = L[h].float() / 255
    x[:, 1::2] = R[h].float() / 255
    return x


def augment(x):
    """Same random transform for the 4 temporal frames of an eye; independent per eye."""
    B = x.shape[0]
    x = x.view(B, 4, 2, 128, 128).transpose(1, 2).reshape(B * 2, 4, 128, 128)
    n = x.shape[0]
    on = (torch.rand(n, device=dev) < 0.5).float()
    ang = (torch.rand(n, device=dev) * 2 - 1) * np.deg2rad(5) * on
    sc = 1 + (torch.rand(n, device=dev) * 2 - 1) * 0.05 * on
    tx, ty = [(torch.rand(n, device=dev) * 2 - 1) * (8 / 64) * on for _ in range(2)]
    th = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                      torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    on = (torch.rand(n, 1, 1, 1, device=dev) < 0.5).float()
    con = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.3 * on
    bri = (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.1 * on
    x = (x * con + bri).clamp(0, 1)
    x = x + torch.randn_like(x) * 0.02 * (torch.rand(n, 1, 1, 1, device=dev) < 0.3).float()
    return x.clamp(0, 1).view(B, 2, 4, 128, 128).transpose(1, 2).reshape(B, 8, 128, 128)


@torch.no_grad()
def predict(m, idx):
    m.eval()
    bs = 1024 if dev.type == "cuda" else 128
    return torch.cat([m(batch_x(torch.from_numpy(idx[i:i + bs]).to(dev))).cpu()
                      for i in range(0, len(idx), bs)]).numpy()


teacher_lid_all = predict(teacher, np.arange(len(Y)))[:, [2, 5]]
teacher_lid = torch.from_numpy(teacher_lid_all).to(dev)


def evaluate(out, idx):
    pred = out[:, [0, 1, 3, 4]] * 90 - 45
    lab = Y[idx][:, [5, 6, 7, 8]]
    return np.sqrt(((pred - lab) ** 2).reshape(-1, 2, 2).sum(-1)).mean(-1)


def summary(e, idx):
    edge = (np.abs(deg[idx]) > 20).any(1)
    return dict(mean=float(e.mean()), p90=float(np.percentile(e, 90)), center=float(e[~edge].mean()),
                edge=float(e[edge].mean()) if edge.any() else float(e.mean()))


def grid(e, idx, step=10):
    d = deg[idx]; edges = list(range(-40, 41, step)); n = len(edges) - 1
    rows = ["          yaw->" + "".join(f"{a:>7}" for a in edges[:-1])]
    for i in range(n):
        r = []
        for j in range(n):
            m = (d[:, 0] >= edges[i]) & (d[:, 0] < edges[i + 1]) & (d[:, 1] >= edges[j]) & (d[:, 1] < edges[j + 1])
            r.append(f"{e[m].mean():7.2f}" if m.sum() >= 5 else "      .")
        rows.append(f"pitch {edges[i]:>4}..{edges[i+1]:<4}" + "".join(r))
    return "\n".join(rows)


fmt = lambda s: json.dumps({k: round(v, 2) for k, v in s.items()})
base_err = evaluate(predict(teacher, va_idx), va_idx)
print("\nORIGINAL model on held-out data (degrees):", fmt(summary(base_err, va_idx)), flush=True)

# ---------------- train ----------------
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
every = 500 if dev.type == "cuda" else 250
best, best_sd, t0 = 1e9, None, time.time()
for step in range(1, steps + 1):
    model.train()
    idx = tr_t[torch.multinomial(w_t, args.batch, replacement=True)]
    out = model(augment(batch_x(idx)))
    gm = gmask[idx].float()[:, None]
    lg = (((out[:, [0, 1, 3, 4]] - G[idx]) ** 2) * gm).sum() / (gm.sum() * 4).clamp(min=1)
    loss = lg + args.lid_weight * F.mse_loss(out[:, [2, 5]], teacher_lid[idx])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % every == 0 or step == steps:
        o = predict(model, va_idx); s = summary(evaluate(o, va_idx), va_idx)
        lid = float(np.abs(o[:, [2, 5]] - teacher_lid_all[va_idx]).mean())
        score = (s["mean"] + s["edge"]) / 2
        tag = ""
        if score < best:
            best, tag = score, " *best"
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        el = time.time() - t0
        print(f"step {step:5d}/{steps}  val mean {s['mean']:.2f} edge {s['edge']:.2f} p90 {s['p90']:.2f}  "
              f"lid drift {lid:.3f}  [{el:.0f}s, ~{el / step * (steps - step) / 60:.0f} min left]{tag}", flush=True)

# ---------------- report + export ----------------
model.load_state_dict(best_sd)
new_out = predict(model, va_idx); new_err = evaluate(new_out, va_idx)
ts = time.strftime("%Y%m%d_%H%M%S")
outdir = os.path.join(HERE, "output"); os.makedirs(outdir, exist_ok=True)
name = f"tuned_temporal_eye_tracking_CUSTOM-multisession_{ts}.onnx"
onnx_path = os.path.join(outdir, name)
export_onnx(model, onnx_path)

import onnxruntime as ort
xs = batch_x(torch.from_numpy(va_idx[:64]).to(dev)).cpu().numpy()
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
ox = sess.run(None, {"input": xs})[0]
diff = float(np.abs(ox - new_out[:64]).max())
io_ok = sess.get_inputs()[0].shape[1:] == [8, 128, 128] and ox.shape == (64, 6)
if not io_ok or diff > 1e-2:
    die(f"Exported model failed its self-check (io ok={io_ok}, max diff={diff:.2e}). Not installing.")

bs, ns = summary(base_err, va_idx), summary(new_err, va_idx)
lines = [f"base: {base_path}", f"new:  {onnx_path}", f"self-check: ok (max |onnx-torch| = {diff:.1e})", "",
         "GAZE ERROR on held-out captures (degrees; lower is better)",
         f"  original:   {fmt(bs)}", f"  fine-tuned: {fmt(ns)}",
         f"  eyelid output mean change vs original: {np.abs(new_out[:, [2, 5]] - teacher_lid_all[va_idx]).mean():.4f}",
         "  (held-out blocks come from the same sessions used for training, so treat these as optimistic;",
         "   the real test is in-headset.)", "", "per capture file (original -> fine-tuned, mean deg):"]
for fi, nm in enumerate(names):
    m = src[va_idx] == fi
    if m.sum():
        lines.append(f"  {nm:50s} n={m.sum():5d}  {base_err[m].mean():6.2f} -> {new_err[m].mean():6.2f}")
lines += ["", "ORIGINAL error by gaze angle (mean deg, '.' = too few samples):", grid(base_err, va_idx),
          "", "FINE-TUNED error by gaze angle:", grid(new_err, va_idx)]
report = "\n".join(lines)
with open(onnx_path.replace(".onnx", "_report.txt"), "w") as f:
    f.write(report)
print("\n" + report + "\n")

if ns["mean"] >= bs["mean"]:
    print("The fine-tuned model is NOT better than your current one on held-out data, so it was not installed.\n"
          f"It is still saved at {onnx_path} if you want to try it anyway.")
elif args.no_install:
    print(f"Saved (not installed): {onnx_path}")
else:
    shutil.copy2(onnx_path, os.path.join(MODELS_DIR, name))
    print(f"Installed: {os.path.join(MODELS_DIR, name)}\n"
          "Select it as the eye model in Baballonia to try it. Your current model is untouched;\n"
          f"switch back to {os.path.basename(base_path)} any time.")
