# babble-gaze-finetune

Improve your **Baballonia (Project Babble) eye-tracking gaze accuracy** by fine-tuning your own
eye model on *all* of your calibration captures instead of just the latest one.

> By **ThermoVR**. Unofficial community tool, not affiliated with Project Babble. Windows and Linux.
> Non-commercial use only. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Why this helps

Baballonia's built-in trainer only sees your most recent calibration (`user_cal.bin`), so the
model learns one exact headset fit. Put the headset on a little differently and gaze can drift,
especially toward the edges and corners.

Baballonia keeps capture files from earlier calibrations, and this tool saves more of them over time.
It then fine-tunes the model you already have on all of them, so it learns to handle several
headset fits. It also:

- gives extra weight to rare gaze angles (edges and corners), where drift is usually worst;
- keeps your blink/eyelid output the same as before;
- measures gaze error on held-out data, before and after, and **only installs the new model if
  it's better**;
- never deletes or overwrites your existing models or settings.

On the author's setup (two calibration sessions), held-out gaze error went from about 11° to
about 3.8°. Your results will depend on how many sessions you have and how well they cover
different gaze angles.

## Requirements

- Windows or Linux with **Baballonia** installed, and at least one completed eye calibration.
- **Python 3.10 or newer**. On Windows, get it from [python.org](https://www.python.org/downloads/)
  and tick "Add python.exe to PATH" when installing. On Linux, use your distro's `python3`
  (on Debian/Ubuntu also `sudo apt install python3-venv`).
- About **5 GB** of free disk space, mostly for PyTorch.
- An **NVIDIA GPU** is strongly recommended, and training takes about 5 minutes on one.
  Without one it runs on the CPU and can take an hour or more.

## How to use it

1. **Download** this repo (green *Code* button → *Download ZIP*) and extract it somewhere
   permanent. Your capture backups are stored in its `archive\` folder.
2. **Double-click `setup.bat`.** This is a one-time step that installs PyTorch into a local `.venv` folder.
3. **Double-click `train.bat`.** It backs up your current captures, trains, prints a report and
   installs the new model if it improved.
4. In **Baballonia**, choose the new eye model, which is named
   `tuned_temporal_eye_tracking_CUSTOM-multisession_<date>.onnx`. Test it in VR.
   - A laser-eye avatar toggle makes gaze drift easy to see.
   - To go back, select your previous model again. Nothing was deleted.

### On Linux

Same steps, using the `.sh` scripts from a terminal in the extracted folder:

```
bash setup.sh            # once
bash train.sh            # back up captures, train, install if better
bash backup_captures.sh  # after every calibration
```

Wherever this README says `.venv\Scripts\python`, use `.venv/bin/python` instead. The tool
looks for Baballonia's data in `~/.config/ProjectBabble` (or `$XDG_CONFIG_HOME/ProjectBabble`).

### Getting better results over time

The more calibration sessions it learns from, the better it handles different headset fits:

1. Run **`backup_captures.bat` right after every calibration.** Baballonia overwrites its capture
   files at each calibration. The backup skips captures that are already saved.
2. During calibration, follow the dot all the way to the edges and corners.
3. Retrain with `train.bat` whenever you have a new session or two.

`gaze_coverage.py` shows how many samples you have at each gaze angle. Run it with
`.venv\Scripts\python gaze_coverage.py archive`.

## Reading the report

The report is also saved next to the model in `output\`. It shows:

- mean, edge (beyond ±20°) and 90th-percentile gaze error, in degrees, for your current model
  and the new one;
- the error for each capture file. A big drop on files from *older* sessions means your old
  model only knew one headset fit;
- the error broken down by gaze angle, so you can see where it improved.

The held-out data comes from the same sessions as the training data, so the numbers are
somewhat optimistic. Testing in-headset is the real check.

## Advanced options

```
.venv\Scripts\python train_gaze.py --help
```

| Option | What it does |
|---|---|
| `--steps N` | Training length. Defaults to 8000 on GPU and 2500 on CPU. |
| `--base path.onnx` | The model to start from. Defaults to the one Baballonia is currently using. |
| `--edge-alpha 0..1` | How much extra weight edge and corner samples get. Defaults to 0.6. |
| `--no-install` | Save the model to `output\` without copying it into Baballonia. |
| `--cpu` | Force CPU training. |

## Troubleshooting

- **"not the model layout this tool supports"**: your Baballonia version uses a different
  eye-model design than the one this tool was built for, so it stops rather than produce a
  broken model.
- **"Too few gaze-labelled samples"**: do a full eye calibration in Baballonia first.
- **"NOT better than your current one"**: usually means you only have one session. Collect
  another calibration, back it up, and retrain.
- **Training is very slow**: you're on CPU. Try `--steps 1000` for a quicker, smaller improvement.

## Privacy

Everything runs locally. Your eye images never leave your PC. `archive\`, `cache\`,
`output\` and all models are excluded from git by `.gitignore`, so don't upload them.

## Credits and license

Built on the capture format and eye-model design from Project Babble's
[BabbleTrainer](https://github.com/Project-Babble/BabbleTrainer) and Baballonia.
Licensed under the **Babble Software Distribution License 1.0**, which allows non-commercial use only. Derived files are listed in
[NOTICE](NOTICE).
