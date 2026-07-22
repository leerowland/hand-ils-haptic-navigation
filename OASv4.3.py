"""
nav_haptics.py - AA-BB Metronome Logic, using a custom RVC2 NN Archive model.

Requirements (on the Raspberry Pi 5):
    pip install --upgrade depthai opencv-python adafruit-circuitpython-tca9548a adafruit-circuitpython-drv2605

Usage:
    python3 nav_haptics.py --model best.rvc2.tar.xz --target-class Cup
"""

import argparse
import math
import queue
import threading
import time

import cv2
import depthai as dai
import board
import busio
import adafruit_tca9548a
import adafruit_drv2605


def parse_args():
    parser = argparse.ArgumentParser(description="OAK-D haptic navigation")
    parser.add_argument(
        "--model",
        default="best.rvc2.tar.xz",
        help="Path to the custom NN Archive (.tar.xz) produced by HubAI",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold for detections",
    )
    parser.add_argument(
        "--target-class",
        default=None,
        help="Which class name to track in Find Mode (skips both menus and starts tracking immediately at launch)",
    )
    return parser.parse_args()


CENTER_TOLERANCE_NEAR_PX = 40  # pixels - "centred" tolerance once the object is at/closer
# than CENTER_TOLERANCE_NEAR_DISTANCE_MM. Small on purpose - require tighter aim right
# before arrival.
CENTER_TOLERANCE_FAR_PX = 140  # pixels - "centred" tolerance once the object is at/further
# than CENTER_TOLERANCE_FAR_DISTANCE_MM. Larger on purpose - be forgiving when there's
# still plenty of distance left to correct course.
CENTER_TOLERANCE_NEAR_DISTANCE_MM = 240  # mm - distance at/below which the NEAR tolerance
# applies in full. Matches STOP_DISTANCE_MM below by default - tune independently if that
# doesn't feel right once you're testing.
CENTER_TOLERANCE_FAR_DISTANCE_MM = 1200  # mm - distance at/beyond which the FAR tolerance
# applies in full. Between the two distances above, tolerance is linearly interpolated.
CENTER_TOLERANCE_DEFAULT_PX = CENTER_TOLERANCE_FAR_PX  # used when depth isn't known yet -
# safer to be lenient before we actually know how close the object is.
# NOTE: if testing shows the box should do the opposite (bigger up close, smaller far
# away), just swap the two _PX values above - get_center_tolerance_px() itself doesn't
# need to change either way.
STOP_DISTANCE_MM = 240  # mm - distance at which we trigger the "arrived" haptic
DEPTH_VALID_MIN_MM = 50  # mm - below this we treat a depth reading as invalid/noise, not a real close-range read
FRAME_SIZE_PX = 640  # camOut is 640x640
BBOX_EDGE_MARGIN_PX = 5  # pixels - how close a bbox edge needs to be to 0/FRAME_SIZE_PX to count as "out of frame"
BEAT_INTERVAL_SECONDS = 0.8  # seconds between each haptic "beat" (directional cue update rate)
DEPTH_SMOOTHING_TAU_SECONDS = 0.25  # time constant for the depth EMA - smoothing runs
# per-frame (as detections arrive) rather than once per beat, so this is expressed as a
# time constant rather than a fixed alpha. This keeps the smoothing behaviour the same
# regardless of the Oak-D's actual frame rate at runtime.
LOST_THRESHOLD = 3  # beats - grace period before "briefly lost" becomes "genuinely lost" in Find Mode

SEARCH_HAPTICON_REPEAT_INTERVAL_SECONDS = 2.0  # seconds before the SAME object, still
# sat centred, gets re-announced.
SEARCH_HAPTICON_SWITCH_INTERVAL_SECONDS = 1.0  # seconds before a DIFFERENT object can
# be announced. Shorter than the repeat interval on purpose - switching should feel
# reasonably responsive - but still long enough that two objects both near frame-centre
# can't flicker back and forth into a rapid-fire alert.

# --- FIND MODE HAPTICON PATTERNS ---
# "Target Acquired": a travelling sweep across all four motors - distinct in *shape*
# (moves through the motors one at a time) from every other cue below.
ACQUIRED_HAPTICON = "24 0.3 24 0.3 24 0.3 24 0.3 24 0.3 24"

# "Arrived / Stop": all four motors fire together in a five-tap rolling pattern
# (short-long-long-short gaps). Firing all motors at once reinforces the
# "everything together = you're done" meaning without needing one long sustained buzz.
ARRIVED_HAPTICON = "10 0.3 10 0.5 10 0.5 10 0.3 10"

# "Still searching": fires only once tracking has been lost for longer than the grace
# period (LOST_THRESHOLD beats), i.e. genuinely lost rather than a one-frame dropout.
# A single soft pulse, repeated once per beat, gives the user a clear "I don't see it
# anymore, feel free to move/rescan" signal that is unmistakably different from the
# silence used for "centred" (on target, don't move) and from ARRIVED_HAPTICON.
SEARCHING_HAPTICON = "3"

# --- SEARCH MODE HAPTICON PATTERNS ---
# One identity cue per known class, so the user can tell *what* was seen without any
# directional meaning attached (Search Mode doesn't guide a hand, it just announces).
# All six use the same base effect (1 = Strong Click) and are told apart purely by tap
# count / rhythm, deliberately not reusing 3, 7, 10, 12, 24, 52, 57 or 118, which are
# all already spoken for by Find Mode cues above - so nothing here can be mistaken for
# a Find Mode signal if the two modes' meanings get mentally blended.
#
# Keys are matched case-insensitively against the model's label names, with
# underscores/extra spaces normalised away (see normalise_label_key()). Double check
# these six strings actually match your model's metadata - the .tar.xz label spelling
# is the source of truth, not this list.
SEARCH_MODE_HAPTICONS = {
    "cup": "1",
    "bottle": "1 0.3 1",
    "smartphone": "1 0.3 1 0.3 1",
    "headphones case": "1 0.3 1 0.3 1 0.3 1",
    "door handle": "1 0.5 1 0.3 1",
    "folded cane": "1 0.3 1 0.5 1",
}
DEFAULT_SEARCH_HAPTICON = "3 0.3 3"  # fallback for any detected label not in the dict above


def normalise_label_key(label_name):
    """Normalise a model label name for looking up SEARCH_MODE_HAPTICONS, so spelling
    variants like "Headphones_Case" and "headphones case" both match the same entry."""
    return label_name.strip().lower().replace("_", " ")


def show_main_menu():
    """Top-level menu. Returns "find", "search", or "exit"."""
    print("\n=== H-ILS Main Menu ===")
    print("  1. Find Mode")
    print("  2. Search Mode")
    print("  3. Exit Program")

    while True:
        choice = input("Enter a number (1-3): ").strip()
        if choice == "1":
            return "find"
        if choice == "2":
            return "search"
        if choice == "3":
            return "exit"
        print("Invalid choice, please try again.")


def choose_target_class(labels, cli_override=None):
    """Show a text menu of available classes plus a "Back to Main Menu" option, and
    return the chosen class name - or None if the user chose to go back.
    If cli_override is given (via --target-class) and valid, skip the menu entirely."""
    if cli_override is not None:
        if cli_override not in labels:
            raise RuntimeError(
                f"--target-class '{cli_override}' not found in model labels: {labels}"
            )
        return cli_override

    back_choice = len(labels) + 1

    print("\nWhat would you like to search for?")
    for i, name in enumerate(labels, start=1):
        print(f"  {i}. {name}")
    print(f"  {back_choice}. Back to Main Menu")

    while True:
        choice = input(f"Enter a number (1-{back_choice}): ").strip()
        if choice.isdigit():
            choice_num = int(choice)
            if 1 <= choice_num <= len(labels):
                return labels[choice_num - 1]
            if choice_num == back_choice:
                return None
        print("Invalid choice, please try again.")


def get_center_tolerance_px(distance_mm):
    """Linearly interpolates the "centred" pixel tolerance based on distance: tight
    (small box) up close, loose (big box) far away, tunable via the four
    CENTER_TOLERANCE_* constants above. Falls back to the FAR value if distance isn't
    known yet, since being lenient is the safer default before we know how close we are."""
    if distance_mm is None:
        return CENTER_TOLERANCE_DEFAULT_PX

    near_d, far_d = CENTER_TOLERANCE_NEAR_DISTANCE_MM, CENTER_TOLERANCE_FAR_DISTANCE_MM
    near_px, far_px = CENTER_TOLERANCE_NEAR_PX, CENTER_TOLERANCE_FAR_PX

    if distance_mm <= near_d:
        return near_px
    if distance_mm >= far_d:
        return far_px

    t = (distance_mm - near_d) / (far_d - near_d)
    return near_px + t * (far_px - near_px)


def get_direction(offset_x_px, offset_y_px, tolerance_px):
    direction_x = "left" if offset_x_px < -tolerance_px else "right" if offset_x_px > tolerance_px else ""
    direction_y = "up" if offset_y_px < -tolerance_px else "down" if offset_y_px > tolerance_px else ""
    result = f"{direction_y} {direction_x}".strip()
    return result if result else "centred"


class HapticController:
    """Plays every hapticon on a single dedicated background thread, so the
    time.sleep() gaps inside a pattern (up to ~1.6s for ARRIVED_HAPTICON) don't
    block the main loop's camera reads, depth updates, or display. All motor-driving
    calls go through this controller, since only one thread should ever be talking
    to the shared I2C bus at a time.

    Two ways to fire a pattern:
      - fire(): best-effort. If a pattern is already playing, this one is dropped
        rather than queued up - a missed directional buzz because the actuator was
        still busy with the previous cue is better than a backlog of stale cues
        playing back late. Used for ACQUIRED/SEARCHING/directional/search-mode cues.
      - fire_priority(): cancels whatever's currently playing and jumps the queue
        immediately. Used only for ARRIVED_HAPTICON - a "you've arrived" signal
        should never be delayed behind something else that's already playing.
    """

    def __init__(self):
        self._queue = queue.Queue(maxsize=1)
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def fire(self, motors, pattern_string):
        try:
            self._queue.put_nowait((motors, pattern_string))
        except queue.Full:
            pass  # actuator's busy - drop it rather than build up a backlog

    def fire_priority(self, motors, pattern_string):
        self._cancel_event.set()  # cut short whatever's currently playing
        while True:  # drain anything already queued - it's stale next to a priority cue
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put((motors, pattern_string))  # queue is now empty, this won't block

    def shutdown(self):
        self._shutdown_event.set()
        self._cancel_event.set()
        self._thread.join(timeout=1.0)

    def _worker(self):
        while not self._shutdown_event.is_set():
            try:
                motors, pattern_string = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._cancel_event.clear()
            self._play_pattern(motors, pattern_string)

    def _play_pattern(self, motors, pattern_string):
        for token in pattern_string.split():
            if self._cancel_event.is_set() or self._shutdown_event.is_set():
                return
            if "." in token:
                self._interruptible_sleep(float(token))
            else:
                effect_num = int(token)
                for drv in motors:
                    drv.sequence[0] = adafruit_drv2605.Effect(effect_num)
                    drv.play()

    def _interruptible_sleep(self, seconds):
        """Sleeps in small steps so fire_priority() can cut it short quickly,
        rather than a single time.sleep() call that can't be interrupted once it's
        already started."""
        step = 0.02
        remaining = seconds
        while remaining > 0:
            if self._cancel_event.is_set() or self._shutdown_event.is_set():
                return
            time.sleep(min(step, remaining))
            remaining -= step


def run_find_mode_session(pipeline, qVideo, detQueue, target_class, target_label_index, motors, haptics):
    """Tracks a single already-chosen target class until it's reached or the user
    presses 'q'. Either way, control returns to the Find Mode object-select menu."""
    drv_up, drv_down, drv_left, drv_right = motors
    all_motors = [drv_up, drv_down, drv_left, drv_right]

    print(f"Tracking class '{target_class}' (label index {target_label_index})")

    # --- LOGIC VARIABLES (fresh for every new target) ---
    detections_this_second = []
    last_print_time = time.time()
    last_confirmed_z = None
    last_depth_update_time = None
    lost_counter = 0
    is_tracking = False
    target_reached = False

    # --- MAIN TRACKING LOOP ---
    while pipeline.isRunning():
        inVideo = qVideo.get()
        inDet = detQueue.tryGet()
        frame = inVideo.getCvFrame()

        bbox_clipped_top_and_bottom = False
        immediate_direction = None

        if inDet is not None:
            for detection in inDet.detections:
                if detection.label == target_label_index:
                    z = detection.spatialCoordinates.z

                    x1, y1 = int(detection.xmin * FRAME_SIZE_PX), int(detection.ymin * FRAME_SIZE_PX)
                    x2, y2 = int(detection.xmax * FRAME_SIZE_PX), int(detection.ymax * FRAME_SIZE_PX)
                    box_center_x = (x1 + x2) / 2
                    box_center_y = (y1 + y2) / 2

                    # Direction is decided once per beat from the averaged pixel
                    # position (unchanged) - that's cheap to average over a window
                    # without introducing meaningful lag.
                    detections_this_second.append((box_center_x, box_center_y))

                    # For the elongated-object heuristic below: does the box run
                    # off both the top and bottom of frame? (Whether it's *centred*
                    # is decided further down, once this frame's depth reading - and
                    # therefore the correct tolerance to judge it against - is final.)
                    bbox_clipped_top_and_bottom = (
                        y1 <= BBOX_EDGE_MARGIN_PX
                        and y2 >= FRAME_SIZE_PX - BBOX_EDGE_MARGIN_PX
                    )

                    # Depth, however, updates the moment a valid reading arrives
                    # (per-frame, ~30Hz) rather than waiting for the beat. This is
                    # what "hand speed" tracking actually depends on - a value that's
                    # already current by the time the beat fires, instead of a fresh
                    # window-average being smoothed from scratch every 0.8s.
                    if z > DEPTH_VALID_MIN_MM:
                        now = time.time()
                        if last_confirmed_z is None:
                            last_confirmed_z = z
                        else:
                            dt = now - last_depth_update_time if last_depth_update_time else 0
                            alpha = (
                                1 - math.exp(-dt / DEPTH_SMOOTHING_TAU_SECONDS)
                                if dt > 0
                                else 0
                            )
                            last_confirmed_z = (last_confirmed_z * (1 - alpha)) + (z * alpha)
                        last_depth_update_time = now

                    # Now that this frame's depth is final, work out the tolerance
                    # to judge "centred" against and use it right away.
                    current_tolerance_px = get_center_tolerance_px(last_confirmed_z)
                    immediate_direction = get_direction(
                        box_center_x - FRAME_SIZE_PX / 2, box_center_y - FRAME_SIZE_PX / 2, current_tolerance_px
                    )

                    # Visual feedback
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # TUNING VISUALISATION - the "centred" tolerance box and its live numbers.
        # Recomputed even on frames with no detection, so the box still reflects the
        # last known distance rather than disappearing/resetting.
        current_tolerance_px = get_center_tolerance_px(last_confirmed_z)
        tol_half = int(current_tolerance_px)
        frame_center = FRAME_SIZE_PX // 2
        cv2.rectangle(
            frame,
            (frame_center - tol_half, frame_center - tol_half),
            (frame_center + tol_half, frame_center + tol_half),
            (255, 0, 0),
            2,
        )
        depth_text = f"{last_confirmed_z:.0f}mm" if last_confirmed_z is not None else "depth unknown"
        cv2.putText(
            frame,
            f"tolerance: {current_tolerance_px:.0f}px @ {depth_text}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        # STOP CHECK - runs every frame (~30Hz), not on the beat. This is the
        # one piece of feedback where waiting up to 0.8s genuinely mattered:
        # a hand closing the last few centimetres can cross STOP_DISTANCE_MM
        # well within a single beat interval. last_confirmed_z is already kept
        # current per-frame above (still through the same EMA, so a single
        # noisy spike still can't trigger it) - this just stops waiting for
        # the beat to go check it.
        #
        # Fallback for elongated objects (bottle, folded cane): at very close
        # range the top and bottom of a long object can run off both edges of
        # frame, which is roughly where depth has been observed to become
        # unreliable and occasionally climb back up rather than staying low.
        # If the box is clipped at both top and bottom AND it's centred, that's
        # a reasonable proxy for "very close and correctly aimed" independent of
        # what the depth reading is doing, so it can trigger arrival on its own.
        elongated_object_close = (
            bbox_clipped_top_and_bottom and immediate_direction == "centred"
        )

        if is_tracking and not target_reached:
            depth_says_stop = last_confirmed_z is not None and last_confirmed_z <= STOP_DISTANCE_MM
            if depth_says_stop or elongated_object_close:
                reason = "depth" if depth_says_stop else "bbox clipped top/bottom + centred"
                print(f"Target: STOP (Arrived) | {reason}")
                haptics.fire_priority(all_motors, ARRIVED_HAPTICON)
                target_reached = True

        cv2.imshow("OAK-D AI View", frame)
        if cv2.waitKey(1) == ord("q"):
            break

        if target_reached:
            print("Target reached - returning to menu.")
            break

        # --- THE AA-BB METRONOME ACTUATOR ---
        current_time = time.time()
        if current_time - last_print_time >= BEAT_INTERVAL_SECONDS:
            if detections_this_second:
                # 1. Calculate Averages - pixel position averaged over the beat
                # window (unaffected by the depth change below).
                avg_box_x = sum(d[0] for d in detections_this_second) / len(detections_this_second)
                avg_box_y = sum(d[1] for d in detections_this_second) / len(detections_this_second)

                offset_x = avg_box_x - FRAME_SIZE_PX / 2
                offset_y = avg_box_y - FRAME_SIZE_PX / 2
                current_direction = get_direction(offset_x, offset_y, get_center_tolerance_px(last_confirmed_z))

                depth_display = f"{last_confirmed_z:.0f}mm" if last_confirmed_z is not None else "depth unknown"

                # --- THE "TARGET ACQUIRED" ALERT ---
                if not is_tracking:
                    print(f"Target Acquired! Locking on... | {depth_display}")
                    haptics.fire(all_motors, ACQUIRED_HAPTICON)
                    is_tracking = True

                # --- STANDARD NAVIGATION ---
                # Stop/arrival is handled every frame, above - this section only
                # ever handles ongoing directional guidance while en route.
                else:
                    print(f"Target: {current_direction} | {depth_display}")
                    has_h = "left" in current_direction or "right" in current_direction
                    has_v = "up" in current_direction or "down" in current_direction

                    # PRIORITY: horizontal (left/right) is corrected first. Vertical
                    # (up/down) cues only start once horizontal reads as centred.
                    if has_h:
                        if "left" in current_direction:
                            haptics.fire([drv_left], "7")
                        else:
                            haptics.fire([drv_right], "12")

                    elif has_v:
                        if "up" in current_direction:
                            haptics.fire([drv_up], "57")
                        else:
                            haptics.fire([drv_down], "52")

                    # CASE C: CENTRED (Silence). Deliberately the only silent state -
                    # "on target, don't move" - lost-tracking has its own distinct
                    # cue below, so silence can't be misread as either one.
                    elif current_direction == "centred":
                        pass

                lost_counter = 0

            else:
                lost_counter += 1
                if lost_counter > LOST_THRESHOLD:
                    # Genuinely lost (past the grace period) - give a clear,
                    # distinct "still searching" cue so this can't be mistaken
                    # for "centred" silence. Repeats once per beat until reacquired.
                    if is_tracking:
                        print("Lost tracking - scanning...")
                    is_tracking = False
                    haptics.fire(all_motors, SEARCHING_HAPTICON)
                else:
                    # Within the grace period: stay silent. This debounces brief,
                    # single-frame dropouts so the user doesn't get a false
                    # "lost it" cue for a momentary tracking blip.
                    print("Briefly lost tracking, predicting...")

            # Reset for next interval
            detections_this_second = []
            last_print_time = current_time

    # Session over (target reached or 'q' pressed) - close the visual window rather
    # than leaving it open while a text menu is waiting for input. It reopens
    # automatically on the next cv2.imshow() call if another target is selected.
    cv2.destroyAllWindows()


def run_find_mode(pipeline, qVideo, detQueue, labels, motors, haptics, cli_override=None):
    """Repeatedly shows the object-select menu and runs a tracking session for
    whatever's picked. Returns to the Main Menu when the user selects
    "Back to Main Menu". If cli_override is given, the very first session skips
    the menu and tracks that class immediately."""
    first_selection = True

    while True:
        override = cli_override if first_selection else None
        first_selection = False

        target_class = choose_target_class(labels, override)
        if target_class is None:
            return

        target_label_index = labels.index(target_class)
        run_find_mode_session(pipeline, qVideo, detQueue, target_class, target_label_index, motors, haptics)


def run_search_mode(pipeline, qVideo, detQueue, labels, motors, haptics):
    """Continuously scans for any of the known classes. Whichever detection is most
    centred gets identified with its hapticon; the same object sat centred doesn't
    repeat the cue more often than SEARCH_HAPTICON_REPEAT_INTERVAL_SECONDS. Returns to
    the Main Menu when the user presses 'q'."""
    drv_up, drv_down, drv_left, drv_right = motors
    all_motors = [drv_up, drv_down, drv_left, drv_right]

    print("\nSearch Mode - scanning for any known object. Press 'q' to return to the menu.")

    last_announced_label = None
    last_announce_time = 0.0

    while pipeline.isRunning():
        inVideo = qVideo.get()
        inDet = detQueue.tryGet()
        frame = inVideo.getCvFrame()

        # Of everything detected this frame, track whichever box is closest to the
        # centre of frame - that's the one we announce.
        best_detection = None
        best_distance = None

        if inDet is not None:
            for detection in inDet.detections:
                x1, y1 = int(detection.xmin * FRAME_SIZE_PX), int(detection.ymin * FRAME_SIZE_PX)
                x2, y2 = int(detection.xmax * FRAME_SIZE_PX), int(detection.ymax * FRAME_SIZE_PX)
                box_center_x = (x1 + x2) / 2
                box_center_y = (y1 + y2) / 2
                distance_from_center = math.hypot(
                    box_center_x - FRAME_SIZE_PX / 2, box_center_y - FRAME_SIZE_PX / 2
                )

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if best_distance is None or distance_from_center < best_distance:
                    best_distance = distance_from_center
                    best_detection = detection

        if best_detection is not None:
            label_name = labels[best_detection.label]
            now = time.time()

            # Which cooldown applies depends on whether this is the same object
            # still sat centred, or a different one taking its place.
            is_new_object = label_name != last_announced_label
            required_interval = (
                SEARCH_HAPTICON_SWITCH_INTERVAL_SECONDS
                if is_new_object
                else SEARCH_HAPTICON_REPEAT_INTERVAL_SECONDS
            )
            cooldown_elapsed = (now - last_announce_time) >= required_interval

            if cooldown_elapsed:
                print(f"Search: {label_name} detected")
                pattern = SEARCH_MODE_HAPTICONS.get(
                    normalise_label_key(label_name), DEFAULT_SEARCH_HAPTICON
                )
                haptics.fire(all_motors, pattern)
                last_announced_label = label_name
                last_announce_time = now
        # else: nothing detected this frame - simply nothing to announce. Both
        # timers keep running regardless, so reappearing quickly doesn't force
        # an instant re-announcement either.

        cv2.imshow("OAK-D AI View", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cv2.destroyAllWindows()


def main():
    args = parse_args()

    # --- 1. LOAD MODEL ---
    nn_archive = dai.NNArchive(args.model)
    labels = nn_archive.getConfig().model.heads[0].metadata.classes

    if not labels:
        raise RuntimeError("This model has no class labels defined.")

    # --- 2. INITIALISE HAPTIC HARDWARE ---
    print("Initialising Haptic Drivers...")
    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        tca = adafruit_tca9548a.TCA9548A(i2c)
        # Multiplexer channels: Down:0, Up:1, Right:6, Left:7
        drv_down = adafruit_drv2605.DRV2605(tca[0])
        drv_up = adafruit_drv2605.DRV2605(tca[1])
        drv_right = adafruit_drv2605.DRV2605(tca[6])
        drv_left = adafruit_drv2605.DRV2605(tca[7])

        for drv in [drv_up, drv_down, drv_left, drv_right]:
            drv.use_LRM()
    except Exception as e:
        print(f"Hardware Error: {e}. Check your I2C wires!")
        return

    motors = (drv_up, drv_down, drv_left, drv_right)
    haptics = HapticController()

    # --- 3. PIPELINE SETUP ---

    device = dai.Device()
    with dai.Pipeline(device) as pipeline:
        camRgb = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_A, sensorFps=30
        )
        monoLeft = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_B, sensorFps=30
        )
        monoRight = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_C, sensorFps=30
        )

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setExtendedDisparity(True)
        stereo.setSubpixel(True)

        spatialDetectionNetwork = pipeline.create(dai.node.SpatialDetectionNetwork)
        spatialDetectionNetwork.setNNArchive(nn_archive)
        spatialDetectionNetwork.setConfidenceThreshold(args.conf)

        imageAlign = pipeline.create(dai.node.ImageAlign)
        imageAlign.setOutputSize(640, 640)

        camOut = camRgb.requestOutput(
            (640, 640), type=dai.ImgFrame.Type.BGR888p, enableUndistortion=True
        )
        monoLeft.requestOutput((640, 480), type=dai.ImgFrame.Type.GRAY8).link(stereo.left)
        monoRight.requestOutput((640, 480), type=dai.ImgFrame.Type.GRAY8).link(stereo.right)

        camOut.link(spatialDetectionNetwork.input)
        camOut.link(imageAlign.inputAlignTo)
        stereo.depth.link(imageAlign.input)
        imageAlign.outputAligned.link(spatialDetectionNetwork.inputDepth)

        detQueue = spatialDetectionNetwork.out.createOutputQueue(maxSize=8, blocking=False)
        qVideo = camOut.createOutputQueue(maxSize=4, blocking=False)

        print("Starting pipeline...")
        pipeline.start()

        # --- 4. MAIN MENU LOOP ---
        # 'q' during either mode returns here to the Main Menu - it no longer quits
        # the whole program outright, since that's now "Exit Program"'s job.
        cli_override = args.target_class  # only ever consumed once, on the very first Find Mode entry

        while True:
            menu_choice = show_main_menu()

            if menu_choice == "exit":
                print("Exiting program.")
                break

            elif menu_choice == "find":
                run_find_mode(pipeline, qVideo, detQueue, labels, motors, haptics, cli_override)
                cli_override = None  # only applies the very first time Find Mode is entered

            elif menu_choice == "search":
                run_search_mode(pipeline, qVideo, detQueue, labels, motors, haptics)

    haptics.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
