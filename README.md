# PCB Photo Overlay

**Version 1.0.0** · [Program diagram](#program-diagram) · [How inspection works](docs/how-it-works.md) · [CNN training](docs/training.md)

Inspect both sides of an assembled PCB from handheld photos. This Python
desktop app aligns each photo to the DXF board outline, draws component
frames from an Altium pick-and-place export and flags missing or unexpected
parts against an Excel bill of materials (BOM).

Registration can isolate the board from attached wires and connectors.
The app corrects residual lens distortion and runs the component classifier
on CUDA or CPU. Zoom into a flagged location, hover for its designator and
score, or export the annotated view as a PNG.

## Try a sample inspection

Watch the 44-second walkthrough to find the missing resistor on **LUMA 01**,
a fictional board with 92 placements.

https://github.com/user-attachments/assets/81d563db-6fcd-4c6e-825c-651f427ac735

[Follow along with the example files](examples/luma-01/) · [Download MP4](https://github.com/Artur86k/pcb-checking-tool/raw/refs/heads/main/examples/luma-01/walkthrough.mp4)

The example includes two AI-generated photos, a matching DXF, pick-and-place
data and an Excel BOM. You can run it without a trained model.

## Quick start

Run `install.bat` on Windows, or use these commands from the repository root
with Python 3.10 or later and Tkinter installed.

```sh
python -m pip install -r requirements.txt
python tools/check_install.py
python -m overlay_tool --version
python -m overlay_tool
```

1. Open a DXF outline, or pass its path at launch with `python -m overlay_tool board.dxf`.
2. Load a top photo, a bottom photo or both. Use the matching side button.
   The app supports JPEG, PNG and camera RAW files including DNG and CR3.
3. Open the Altium pick-and-place text file and the Excel BOM. Check that the
   outline and component frames align with the board. Dashed frames indicate
   estimated package sizes.
4. Select **Check presence**. Review red frames and any positions hidden by
   wires. Green frames indicate agreement with the expected assembly.

**Using your own board?** Keep private design data, photographs and
trained weights local. For CNN inspection, place the trained
`presence_cnn.pt` and matching `presence_cnn.json` in `golden/`.
Without the model or PyTorch, the app offers a less reliable color check.

## Program diagram

The left side follows a desktop inspection from file loading to the final
overlay. The right side shows how the training tools prepare the model.

[Open the full-size diagram](docs/program-diagram.svg)

![PCB inspection pipeline, component verdicts and offline CNN training](docs/program-diagram.svg)

## Distortion self-calibration

A single homography can't absorb phone-lens radial distortion or board
flex — component frames drift off their parts toward the frame edges (up
to ~0.9 mm measured on an S23 Ultra). The presence check therefore
self-calibrates each photo on the components themselves: every part is
located by template-matching against its footprint group's median
template, a degree-3 polynomial offset field is robust-fitted to the
residuals, and the board raster is remapped accordingly
(`overlay_tool/distortion.py`). Median frame-to-part offset drops from
~0.22 mm to ~0.05 mm; the displayed overlay switches to the corrected
raster after a presence check. No checkerboard or calibration shots
needed — any populated board is its own target.

## Presence check

The **Check presence** button compares the board against the BOM (open it
with **Open BOM…**; the "Не устанавливается" row defines DNP positions).
Verdict frames: **green** = board matches the BOM (part mounted where
expected, or DNP/not-in-BOM position empty); **red** = mismatch (expected
part missing, or a part mounted on a DNP/unknown position). Hover a frame
for the verdict and score. Without a BOM, the P&P comment "Не устанавливается"
marks DNP positions. Test points and positions more than 1 mm outside the
outline bounds are skipped. Two detection backends:

- **CNN** (preferred): a small TorchScript classifier over body-aligned
  64×64 ROIs, used when `golden/presence_cnn.pt` exists and `torch` is
  installed. Train it on your own board set with
  `tools/build_presence_dataset.py` (crops + BOM labels from every photo),
  then `tools/audit_labels.py` (k-fold audit that finds sites where the
  photographed unit credibly disagrees with the BOM — genuinely missing
  parts must not be learned as "populated"), then
  `tools/train_presence_cnn.py`.
  Step-by-step training instruction: [docs/training.md](docs/training.md).
  Unlike color rules it survives green interposer-mounted BGAs and
  translucent passives (~98% held-out accuracy on a 17-photo set).
- **Color heuristic** (fallback): fraction of solder-mask-colored pixels
  inside the body frame.

## Capture and review

Photos should be shot as perpendicular as possible on a dark, matte
background. Keep the whole board in frame. A lead or connector can extend
outside the board. The app checks the segmented shape against the DXF and
tries to isolate the board from protruding cables. Verify any components
hidden by wires manually.

Use the wheel to zoom, drag to pan and adjust photo opacity to inspect the
alignment. The app saves file choices and window geometry in
`~/.pcb_overlay_tool.json`.

## Speed and diagnostics

The app automatically uses CUDA for the CNN when supported by the installed
PyTorch build and GPU. If CUDA fails, the same network retries on the CPU.
To choose a device in PowerShell, set the preference before launch.

```powershell
$env:PCB_CNN_DEVICE = "cpu"  # auto (default), cpu, or cuda
python -m overlay_tool
```

The status bar shows the device and inspection worker time. The rotating
log at `~/.pcb_overlay_tool.log` records registration, photo loading,
distortion fitting, warping and classification times in seconds. A recovered
outline is marked `recovered=True`. The app retains up to 640 MiB of decoded
pixels per side to avoid reopening large photos. Reopen any photo changed
on disk before checking it again.

Run `python -m unittest discover -v` for the synthetic regression tests.

## Inspection limits

The classifier checks whether a part appears mounted. A green frame does
not verify its electrical value, polarity, precise placement or solder quality.

## Acknowledgments

- **[Artur86k](https://github.com/Artur86k)** — Project owner, engineering, testing and validation.
- **Claude** — Initial development and algorithm implementation.
- **ChatGPT (Codex)** — Code review, performance improvements, photo registration enhancements, regression testing, documentation and demonstration materials.

## License

PCB Photo Overlay is available under the [MIT License](LICENSE).
