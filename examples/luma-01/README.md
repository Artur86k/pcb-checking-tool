# LUMA 01 · Find the missing resistor

[Download the walkthrough (44 seconds, 1080p MP4)](https://github.com/Artur86k/pcb-checking-tool/raw/refs/heads/main/examples/luma-01/walkthrough.mp4)

LUMA 01 is a fictional 40 × 77 mm board. The bill of materials requires
a 4.7 kΩ resistor at **R42**. The bottom photo shows two bare pads there.

[![Walkthrough preview showing both sides of LUMA 01 in PCB Photo Overlay](preview.jpg)](walkthrough.mp4)

## Follow along

Use the [quick start](../../README.md#quick-start) to install and launch
the app. Choose the files in this folder, replacing any files restored
from your previous session. Leave **Component frames** enabled.

| Video | Control | File or action | What to look for |
| --- | --- | --- | --- |
| 0:04 | Open BRD outline | [luma-01.dxf](luma-01.dxf) | The notch and chamfer identify the board orientation. |
| 0:08 | Open PCB top | [top.png](top.png) | The magenta outline follows the top edge and notch. |
| 0:12 | Open PCB bot | [bottom.png](bottom.png) | The notch appears on the right. No manual mirroring is needed. |
| 0:16 | Open P&P | [placements.txt](placements.txt) | Frames appear around 42 top and 50 bottom positions. |
| 0:21 | Open BOM | [bom.xlsx](bom.xlsx) | All 92 positions are required. |
| 0:26 | Check presence | Choose **Yes** if prompted to use the color check. | The status bar reports one missing part and no unexpected parts. |
| 0:33 | Zoom and hover | Scroll up over the red frame near the center of the bottom view. | The status bar identifies R42. Look for the gap between the pads. |
| 0:39 | Home, then Save overlay PNG | Choose an output path. | The PNG shows both annotated views. |

The video uses the real app with scripted file selections, added captions
and a pointer. It skips dialogs and shortens waiting times. There is no audio.

## Reproduce the result

The recording uses the color check in a checkout without trained weights.
A locally installed CNN may give different results. To run the same color
check even if you have a model installed, run the regression test from the
repository root.

```sh
python -m unittest tests.test_luma_example -v
```

The recorded outline intersection over union (IoU) was **0.998** on top
and **0.999** on the bottom. These values measure how well the board
silhouettes align. Always confirm component alerts visually, especially
when using the color check.

## How the example was made

The top was generated from text. The only image reference for the reverse
side was the generated top. The outline, component locations and package
sizes were fitted to these images. All part numbers and values are
fictional. Use these files to learn the workflow. They have no electrical
design behind them and cannot establish accuracy on real assemblies.

<details>
<summary>Image generation prompts</summary>

**Top · text to image**

Photorealistic electronics bench photograph for a public software demo. A single completely fictional small electronic controller printed circuit board, COMPONENT SIDE UP, lying perfectly flat by itself on a uniform very dark charcoal antistatic mat. Portrait format, camera looking straight down at 90 degrees, almost orthographic. Entire board and every edge visible, axis aligned, filling 87% of the image height, surrounded on all sides by ample plain dark background. Board is a tall rectangle approximately 2.0 times taller than wide with small rounded corners. IMPORTANT asymmetric outline: on the LEFT long edge about 25% of the way down from the top, a prominent semicircular inward cutout, radius 14% of board width, like a big half-circle bite taken out of its edge. Bottom RIGHT corner has a straight diagonal chamfer cutting off 18% of the board width. A thin uninterrupted gold border follows the full perimeter including the cutout. Four gold annular mounting holes. Glossy deep emerald green solder mask, gold plated pads, precise white silkscreen, fine routed tracks and tiny vias, realistic solder joints, neat assembly. A prominent square dark MCU with fine silver gull-wing pins on all four sides near center, a smaller 8-pin chip, silver quartz crystal, groups of evenly spaced little resistors and beige capacitors, a small white board socket near the top edge (entirely on the board, no overhang), test pads and gold pads with no components at a few locations. Good use of empty green space. Minimal white board name "LUMA 01" on the PCB near the bottom, no company names, no branding, no serial number, no QR codes, no labels outside the PCB. Physically realistic, very crisp macro detail all in focus, diffused soft neutral overhead light with gentle metallic highlights, no dramatic shadows. No other objects, no cables or hands. This is a new original design, not an existing product. Output one 1024x1536 portrait photograph.

**Bottom · generated top as the reference**

Take a second realistic product photograph in the same setup showing the REVERSE SIDE of this fictional double-sided PCB. The board has been turned over left-to-right like a book. Geometry is critical: horizontally MIRROR its exact silhouette, gold perimeter, four holes, background, scale and framing. The half-round bite is now on the RIGHT edge above center, chamfer at bottom LEFT. Keep the top and bottom at the same heights. The reverse side must have a COMPLETELY DIFFERENT assembly and NO central large square chip, no crystal, no socket. Replace ALL original face details with attractive realistic back side circuitry. Dark green soldermask, many fine routed traces, tiny vias, rows of glossy gold test points, a small black SOIC-8 package halfway down the left side, one other small black rectangular IC in lower right, several neat rows of tiny discrete resistors and beige capacitors, generous open green space. Add one visibly EMPTY unpopulated resistor footprint with two distinct, small, shiny silver rectangular pads and a gap of green solder mask between them inside a thin white rectangular silkscreen in clear space near the center. Only small white text 'LUMA 01' reads normally left-to-right near lower edge. Sharp focus, neutral even diffuse light, top-down orthographic macro shot. Portrait 1024x1536. Only the single new back-side photo, no other objects, no watermarks, no branding.

</details>
