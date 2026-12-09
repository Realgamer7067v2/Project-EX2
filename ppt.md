# Vision Workbench: Reading Vehicle Plates from Video

PowerPoint outline for a college project exhibition · 8 slides · about 5 minutes

Copy the **On slide** text into PowerPoint and put the rest in speaker notes. Use generated plates in visuals.

## Slide 1 · The project

**On slide**
- Vision Workbench
- Vehicle plate detection, multi-frame OCR, and visual review
- [Team members] · [Course / college]

**Say:** We built a local computer-vision workstation that reads vehicle plates from video and shows the frames behind a result so someone can check what the software actually saw.

## Slide 2 · Why a moving plate is hard to read

**On slide**
- A fast or distant car may give us only a few useful frames.
- Motion blur, glare, small plates, and steep angles hide characters.
- A mistaken character can point to a different vehicle.

**Say:** Optical character recognition, or OCR, turns pixels into text. If a plate is only a few dozen pixels wide, the difference between a B and a D may be just a couple of pixels. Nearby frames might show more detail, but not if all of them have the same severe blur.

**Visual:** Show three generated crops of the same fictional plate: small, blurred, and clear.

## Slide 3 · How the system works

**On slide**
1. **Detect:** YOLO finds a box around each possible plate.
2. **Track:** Link nearby boxes across frames.
3. **Read:** Filter poor crops and run FastPlateOCR.
4. **Decide:** Require matching reads from distinct frames. Keep uncertain results separate.

**Say:** The detector locates the plate; the OCR model reads it. In the default offline plate pipeline, two qualifying frames must agree without a conflicting qualified read. A matching pair is still an OCR result, not independent proof of the registration. The standard minimum crop width is 48 pixels.

**Visual:** Video → plate boxes → frame crops → OCR → accepted by the app / needs review / unreadable.

## Slide 4 · What multiple frames can add

**On slide**
- Align crops first so the characters overlap.
- Combine useful detail across frames, then run OCR.
- Keep recovered text as a review candidate.

**Say:** In one selected generated example with different blur across the burst, OCR on a reconstruction from the first seven crops was wrong. The reconstruction from all 36 matched the known synthetic plate. Two of nine supported 36-frame cases improved in that experiment. In the severe-smear control, neither output was accepted.

**Visual:** The two reconstructions side by side, labeled **7 crops** and **36 crops**. Add the severe control as a small third panel.

## Slide 5 · What we measured

**On slide**

| Minimum source width | Exact reads, out of 128 synthetic target cases | Wrong confirmations | OCR attempts |
| --- | ---: | ---: | ---: |
| 48 px | 29 | 0 | 75 |
| 40 px | 55 | 0 | 201 |
| 32 px | 71 | 1 | 307 |

**Say:** This was a controlled CPU benchmark using generated footage and the same scripted boxes for each cutoff. Smaller crops increased exact reads but also increased computation. The 32-pixel setting accepted a wrong string. A road comparison also exposed an early misread at 40 pixels, so we kept the 48-pixel default. The table is not a field accuracy or speed claim.

## Slide 6 · How a result can be inspected

**On slide**
- Step through exact source crops or play the local measured replay.
- Show the two original crops that supported a confirmed offline read.
- Export verified crops or a short review clip without rerunning OCR.
- See whether a track was too small, had weak OCR, or lacked agreement.

**Say:** A clear-looking screenshot is not necessarily the frame that the OCR agreed on. Workbench records the exact frame indices and regions used in the offline decision. The crop exporter checks the saved pixel digests before writing an export.

## Slide 7 · What still fails

**On slide**
- Severe blur and tiny crops can remain unreadable.
- A tracker can accidentally switch vehicles, even without changing its track ID.
- More frames help only when they show the same vehicle.

**Say:** In a generated late-review test, later crops recovered 12 exact review candidates. They also returned the other car’s plate in all six designed track takeovers. That experiment stays offline. Similar-looking cars, glare, and uncertain detections still need human review and better field testing.

## Slide 8 · Where it goes next

**On slide**
- Collect labeled clips across speeds, lighting, camera angles, and plate formats.
- Track exact reads, wrong accepts, abstentions, and processing time separately.
- Validate on the target camera and hardware before claiming real-time accuracy.

**Say:** The main idea is simple: use more than one frame when it helps, keep the original evidence, and admit when the footage is not good enough to read. Workbench also supports marking and counting repeat objects on a conveyor; the plate pipeline is the main exhibition story.

### Quick answers for judges

- **Why not just sharpen the frame?** Sharpening cannot restore detail that the camera never captured. Different frames can provide complementary detail, but a stack of equally smeared frames can still be unreadable.
- **Does it measure vehicle speed?** No. This project detects, tracks, and reads plates; the shown replay pace is for inspection, not a measurement of vehicle speed.
- **What does “confirmed” mean here?** The read passed the app's agreement rule. It is not a guarantee that the string is correct.
- **What is already measured?** Controlled CPU experiments and local browser replay. Real-world accuracy, throughput, and target-camera performance still need labeled validation.

### Source notes

- [Project overview and operation](README.md)
- [Measured 7-versus-36 replay](README.md#measured-plate-replay)
- [Width-gate experiment](README.md#compare-source-width-gates-offline)
- [Late-review experiment](README.md#evaluate-later-crops-for-offline-plate-review)
- [Offline vote evidence and export](README.md#trace-the-votes-behind-a-confirmed-replay-read)
