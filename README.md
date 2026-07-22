# H-ILS — Hand Instrument Landing System

**A haptic object-acquisition wearable for visually impaired users**

*MSc Data Science & AI dissertation project (in progress)*

## The problem

Most assistive tech for visually impaired (BVI) users focuses on navigation and obstacle avoidance — getting around a room safely. Far less exists for the "last inch" problem: once you're in the right room, how do you find and pick up a specific object that's been moved from where you remember leaving it? H-ILS targets that gap directly — silent, hands-guided acquisition of everyday objects, named after the aviation Instrument Landing System it borrows its guidance concept from (an aircraft steered down a beam toward a runway; here, a hand steered toward an object).

## How it works

A handheld unit combines:
- **OAK-D Lite** — depth-sensing camera with an onboard Myriad X VPU, running a custom-trained YOLO model directly on-device (no cloud dependency, keeping latency low)
- **Raspberry Pi 5** — central compute, handling haptic control and pipeline orchestration
- **Custom haptic PCB** — 4x DRV2605L LRA drivers via a TCA9548A I2C multiplexer, hand-soldered, driving directional actuators (up/down/left/right) built into the handle

The system finds a target object, guides the user's hand toward it with directional vibration, and confirms arrival — all without a screen or audio.

### Two modes

- **Find Mode** — pick a specific object (cup, bottle, smartphone, headphones case, door handle, folded cane); the device tracks it and guides your hand to it
- **Search Mode** — scan the room freely; the device identifies whichever known object is most centred in view and announces *what* it is via a distinct per-class hapticon (no directional meaning — just identification)

## Results

- Custom YOLO model: **mAP50 = 0.771**, recall = 0.714 on a held-out test set
- Stable tracking maintained up to **3 metres** — practical range for a room in a typical home
- Runs fully on-device: inference on the OAK-D's VPU, haptic control on the Pi 5, no network dependency and no cloud latency

## Engineering highlights

- **Threaded haptic controller with priority interrupts.** Haptic patterns run on a dedicated background thread so multi-second patterns (e.g. the arrival cue) never block the camera/vision loop. Most cues are best-effort (dropped if the actuator's busy — a missed buzz beats a backlog of stale ones), but the "arrived" cue can pre-empt anything currently playing, since it should never be delayed.
- **Distance-adaptive centring tolerance.** Rather than a fixed "on target" pixel box, the tolerance linearly interpolates between a tight box up close and a looser one far away — forgiving when there's plenty of room to correct course, precise right before arrival.
- **Depth decoupled from direction.** Bounding-box detections stay reliable at greater distances than the depth sensor's readings do, so arrival distance (depth) and directional guidance (pixel-space) are handled independently rather than gating one on the other.
- **Iterative hardware design.** Four handle revisions were needed to solve vibration bleed-over between actuators — moving from a bare cardboard tube through physically isolated actuator housings to a mass-loaded design (steel nuts + weighted actuator pads) that finally made the four directions reliably distinguishable by feel.

## Model training & deployment pipeline

The custom object-detection model (YOLO26n) was fine-tuned via transfer learning on a bespoke 6-class dataset (cup, bottle, smartphone, headphones case, door handle, folded cane), then converted for on-device inference:

1. **Training** — [`H_ILS_CV_Training.ipynb`](./H_ILS_CV_Training.ipynb), run on Google Colab (T4 GPU). Augmentation was tuned for handheld, close-range household shots rather than generic photos (mild rotation, stronger brightness jitter, horizontal flip).
2. **Evaluation** — tested on a held-out split never seen during training: **mAP50 = 0.771**, recall = 0.714.
3. **Export** — `.pt` → OpenVINO IR (locally, via Ultralytics' export).
4. **Compilation** — OpenVINO IR → RVC2 `.superblob` via [Luxonis Hub](https://hub.luxonis.com), the final artifact `OASv4.3.py` loads directly onto the OAK-D's VPU.

Compiled model weights aren't committed to this repo (binary build artifacts bloat git history) — the current `.superblob` is hosted on [Hugging Face](https://huggingface.co/LeeRowland1996/hand-ils-yolo26n-rvc2/resolve/main/best.rvc2.tar.xz).

## Design philosophy

A recurring theme in this project: for an assistive device like this, **hyper-personalisation may matter more than generalisation**. A user mostly cares about recognising *their* cup, *their* phone — not an arbitrary one from a generic dataset. The system doubles as its own data-capture tool (the handle can be repurposed to gather bespoke training images), pointing toward a future where the device could be retrained on a user's own belongings without requiring ML expertise.

## Current version

**Software:** OAS v4.3. Both modes are implemented and working: Find Mode guides a hand to a chosen object; Search Mode scans and identifies any known object in view.
 
**Hardware — handle:** 4th revision, developed separately from the software versioning (see [Engineering highlights](#engineering-highlights) for why it took four iterations to solve vibration bleed-over).
 
**Hardware — haptic system:** 2nd revision — moved from breadboard prototyping (drivers and multiplexer wired directly, taped to cardboard) to a custom PCB designed in EasyEDA, with everything soldered directly onto the board for a fully modular, swappable design.

## Next steps

A GUI/hapticon menu for Search Mode, a depth-sensing quirk on the Folded Cane class at close range, and further handle ergonomics work.

## Stack

Python, OpenCV, DepthAI (Luxonis), Ultralytics YOLO, Adafruit CircuitPython (DRV2605, TCA9548A), Raspberry Pi 5, OAK-D Lite
