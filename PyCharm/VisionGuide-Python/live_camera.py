import cv2
import time
import threading
import subprocess
import asyncio
import tempfile
import queue
import json
from pathlib import Path

import numpy as np

from detect import (
    CONFIDENCE,
    IOU_THRESHOLD,
    VOICE_NAME,
    VOICE_RATE,
    VOICE_PITCH,
    NEURAL_VOICE_TIMEOUT,
    offline_voice,
    PLURAL_LABELS,
    describe_objects,
    get_device,
    load_detection_model,
    classify_yolo_result,
    draw_classified_detections,
    format_object,
    load_segmentation_model,
    run_segmentation,
    create_segmentation_visualization
)
from perception.object_classifier import detection_priority_score

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

TARGET_FPS = 15
CAMERA_FRAME_MAX_AGE = 1.0
YOLO_IMAGE_SIZE = 640

SEGMENTATION_INTERVAL = 30
SEGMENTATION_WIDTH = 320
SEGMENTATION_HEIGHT = 240

VOICE_COOLDOWN = 6
VOICE_MIN_INTERVAL = 3.0
NEURAL_VOICE_RETRY_DELAY = 30.0
VOICE_TRACK_CONFIRMATION_FRAMES = 3
VOICE_ZONE_CONFIRMATION_FRAMES = 4
VOICE_TRACK_MEMORY_FRAMES = 10

MODEL_MIN_CONFIDENCE = 0.15
MIN_CONFIDENCE_THRESHOLD = 0.20
MAX_CONFIDENCE_THRESHOLD = 0.50
CONFIDENCE_STEP = 0.05

UNCERTAINTY_MIN_CONFIDENCE = 0.18
UNCERTAINTY_MAX_CONFIDENCE = 0.30
UNCERTAINTY_CONFIRMATION_FRAMES = 18
UNCERTAINTY_COOLDOWN_SECONDS = 25
UNCERTAINTY_CENTER_MIN = 0.25
UNCERTAINTY_CENTER_MAX = 0.75
UNCERTAINTY_BOTTOM_MIN = 0.68
UNCERTAINTY_MIN_AREA = 0.004
UNCERTAINTY_LABELS = {
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
    "stairs", "staircase", "pothole", "curb", "kerb",
    "construction barrier", "barrier", "traffic cone", "bollard",
    "pole", "manhole", "person", "pedestrian", "wheelchair", "dog",
}

SETTINGS_PATH = Path(__file__).with_name("visionguide_settings.json")

VOICE_POSITION_PHRASES = {
    "left": "on the left",
    "center": "near the center",
    "right": "on the right",
}

LIVE_WINDOW = "VisionGuide AI - Live"
SEGMENTATION_WINDOW = "VisionGuide AI - Segmentation"


class LiveSettings:
    def __init__(self):
        saved = {}

        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
        if not isinstance(saved, dict):
            saved = {}

        self.confidence_threshold = self._clamp_threshold(
            saved.get("confidence_threshold", CONFIDENCE)
        )
        self.uncertainty_alerts = bool(
            saved.get("uncertainty_alerts", True)
        )

    @staticmethod
    def _clamp_threshold(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = CONFIDENCE

        value = min(
            MAX_CONFIDENCE_THRESHOLD,
            max(MIN_CONFIDENCE_THRESHOLD, value),
        )
        return round(round(value / CONFIDENCE_STEP) * CONFIDENCE_STEP, 2)

    def adjust_confidence(self, delta):
        updated = self._clamp_threshold(
            self.confidence_threshold + delta
        )
        if updated == self.confidence_threshold:
            return False

        self.confidence_threshold = updated
        self.save()
        return True

    def toggle_uncertainty_alerts(self):
        self.uncertainty_alerts = not self.uncertainty_alerts
        self.save()

    def save(self):
        try:
            SETTINGS_PATH.write_text(
                json.dumps(
                    {
                        "confidence_threshold": self.confidence_threshold,
                        "uncertainty_alerts": self.uncertainty_alerts,
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            print(f"Unable to save settings: {error}")


class CameraStream:
    def __init__(self, camera_index=0):
        self.camera = cv2.VideoCapture(
            camera_index,
            cv2.CAP_AVFOUNDATION
        )

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(camera_index)

        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError(
                "Unable to open camera. Check macOS camera permissions."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame = None
        self.captured_at = None
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self._update,
            daemon=True
        )
        self.thread.start()

    def _update(self):
        try:
            self._read_frames()
        finally:
            # Only the reader can safely release a device blocked in read().
            self.camera.release()

    def _read_frames(self):
        while self.running:
            try:
                success, frame = self.camera.read()
            except cv2.error:
                success, frame = False, None

            if not success or frame is None or frame.size == 0:
                with self.lock:
                    self.frame = None
                    self.captured_at = None
                time.sleep(0.1)
                continue

            with self.lock:
                self.frame = frame
                self.captured_at = time.monotonic()

    def read(self):
        with self.lock:
            frame = self.frame
            self.frame = None
            if frame is None or not self._has_fresh_frame():
                return None

            return frame, self.captured_at

    def _has_fresh_frame(self):
        return (
            self.captured_at is not None
            and time.monotonic() - self.captured_at <= CAMERA_FRAME_MAX_AGE
        )

    def has_fresh_frame(self):
        with self.lock:
            return self._has_fresh_frame()

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)


class SegmentationWorker:
    def __init__(self, device):
        self.device = device

        self.lock = threading.Lock()
        self.new_frame = threading.Event()

        self.frame = None
        self.result = None
        self.generation = 0
        self.failed = False
        self.release_model = False
        self.running = True

        self.thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            if not self.running or self.failed:
                return
            self.frame = frame
            self.new_frame.set()

    def clear(self, retry=False, release_model=False):
        with self.lock:
            self.frame = None
            self.result = None
            self.generation += 1
            if retry:
                self.failed = False
            if release_model:
                self.release_model = True
                self.new_frame.set()

    def status(self):
        with self.lock:
            if self.failed:
                return "Unavailable (toggle S to retry)"
            return "Ready" if self.result is not None else "Waiting for analysis"

    def get_result(self):
        with self.lock:
            if self.result is None:
                return None

            return self.result

    def _run(self):
        processor = None
        model = None
        while self.running:
            self.new_frame.wait()

            with self.lock:
                self.new_frame.clear()
                if not self.running:
                    break
                if self.release_model:
                    processor = None
                    model = None
                    self.release_model = False
                if self.frame is None or self.failed:
                    continue

                frame = self.frame
                self.frame = None
                generation = self.generation

            try:
                if processor is None:
                    processor, model = load_segmentation_model(self.device)
                    with self.lock:
                        if generation != self.generation:
                            continue
                frame = cv2.resize(
                    frame,
                    (SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                segmentation = run_segmentation(
                    frame,
                    processor,
                    model,
                    self.device
                )

                visualization = create_segmentation_visualization(
                    frame,
                    segmentation,
                    model
                )

                with self.lock:
                    if generation == self.generation:
                        self.result = visualization

            except Exception as error:
                with self.lock:
                    if generation == self.generation:
                        self.failed = True
                        self.result = None
                print(f"Segmentation error: {error}")

    def stop(self):
        with self.lock:
            self.running = False
            self.generation += 1
            self.new_frame.set()
        self.thread.join(timeout=3)


class VoiceManager:
    def __init__(self):
        self.enabled = True
        self.voice = VOICE_NAME

        self.last_message = ""
        self.last_time = 0.0
        self.last_speech_start = float("-inf")

        self.speech_queue = queue.Queue(maxsize=1)
        self.running = True
        self.process = None
        self.busy = False
        self.lock = threading.Lock()
        self.generation = 0
        self.status = "Ready"
        self.neural_retry_at = 0.0

        self.thread = threading.Thread(
            target=self._speech_worker,
            daemon=True
        )
        self.thread.start()

        print("macOS system voice" if offline_voice() else f"Neural voice: {self.voice}")

    def speak(self, message, force=False, interrupt=False):
        if not self.enabled or not message:
            return False

        now = time.monotonic()

        with self.lock:
            if not self.running:
                return False

            if not force and (
                message == self.last_message
                and now - self.last_time < VOICE_COOLDOWN
            ):
                return False

            if (
                not force
                and now - self.last_speech_start < VOICE_MIN_INTERVAL
            ):
                return False

            if interrupt:
                self._cancel_locked()
            elif self.busy:
                # Keep automatic events in the narrator (where they can be
                # revalidated) while the current voice is still synthesizing.
                return False

            try:
                self.speech_queue.put_nowait((message, self.generation))
            except queue.Full:
                return False

            self.busy = True
            self.last_message = message
            self.last_time = now
            self.last_speech_start = now
            return True

    def _cancel_locked(self):
        self.generation += 1
        self.busy = False
        self.status = "Ready"
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        try:
            self.speech_queue.get_nowait()
            self.speech_queue.task_done()
        except queue.Empty:
            pass

    def cancel_pending(self):
        with self.lock:
            if self.running:
                self._cancel_locked()

    def display_status(self):
        with self.lock:
            return self.status if self.enabled else "Off"

    def _set_status(self, generation, status):
        with self.lock:
            if not self.running or generation != self.generation:
                return False
            self.status = status
            return True

    def _play(self, command, generation):
        with self.lock:
            if not self.running or generation != self.generation:
                return
            process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.process = process

        try:
            returncode = process.wait()
        finally:
            with self.lock:
                if self.process is process:
                    self.process = None
        if returncode:
            raise RuntimeError(f"{command[0]} exited with code {returncode}")

    def _speech_worker(self):
        while True:
            item = self.speech_queue.get()

            if item is None:
                self.speech_queue.task_done()
                break

            message, generation = item
            try:
                self._speak_message(message, generation)
            finally:
                with self.lock:
                    if generation == self.generation:
                        self.busy = False
                self.speech_queue.task_done()

    def _speak_message(self, message, generation):
        if not offline_voice() and time.monotonic() >= self.neural_retry_at:
            if not self._set_status(generation, "Preparing neural voice"):
                return
            try:
                import edge_tts

                with tempfile.TemporaryDirectory(prefix="visionguide-voice-") as directory:
                    audio_path = str(Path(directory) / "speech.mp3")
                    communicate = edge_tts.Communicate(
                        message, self.voice, rate=VOICE_RATE, pitch=VOICE_PITCH
                    )
                    asyncio.run(self._save_audio(communicate, audio_path))
                    if self._set_status(generation, "Speaking (neural voice)"):
                        self._play(["/usr/bin/afplay", audio_path], generation)
                        self._set_status(generation, "Neural voice ready")
                return
            except Exception as error:
                if not self._set_status(generation, "Neural voice unavailable"):
                    return
                self.neural_retry_at = time.monotonic() + NEURAL_VOICE_RETRY_DELAY
                print(f"Neural voice unavailable: {error}")

        if self._set_status(generation, "Speaking (macOS system voice)"):
            try:
                self._play(["/usr/bin/say", message], generation)
                self._set_status(generation, "macOS system voice ready")
            except (OSError, RuntimeError) as error:
                if self._set_status(generation, "Unavailable"):
                    print(f"System voice unavailable: {error}")

    @staticmethod
    async def _save_audio(communicate, audio_path):
        await asyncio.wait_for(communicate.save(audio_path), timeout=NEURAL_VOICE_TIMEOUT)

    def stop(self):
        with self.lock:
            if not self.running:
                return
            self.running = False
            self._cancel_locked()
            self.speech_queue.put_nowait(None)

        self.thread.join(timeout=0.1)


class SceneEventNarrator:
    def __init__(self):
        self.frame_number = 0
        self.tracks = {}
        self.pending_events = {}

    def clear(self):
        self.tracks.clear()
        self.pending_events.clear()

    @staticmethod
    def _track_key(detection):
        track_id = detection.get("track_id")

        if track_id is not None:
            return ("track", track_id)

        return (
            "fallback",
            detection.get("label", "unknown"),
            detection.get("position", "unknown"),
        )

    def _queue_event(self, kind, track_key, state, position):
        event_key = (kind, state["label"], position)
        event = self.pending_events.setdefault(
            event_key,
            {
                "kind": kind,
                "label": state["label"],
                "category": state["category"],
                "position": position,
                "priority": state["priority"],
                "track_keys": set(),
                "created_at": self.frame_number,
            },
        )
        event["priority"] = min(event["priority"], state["priority"])
        event["track_keys"].add(track_key)
        state["pending_events"].add(event_key)

    def update(self, detections):
        self.frame_number += 1
        seen_tracks = set()

        for detection in detections:
            position = detection.get("position")

            if position not in VOICE_POSITION_PHRASES:
                continue

            track_key = self._track_key(detection)
            # Multiple untracked boxes for the same label and zone count
            # as a single frame of evidence.
            if track_key in seen_tracks:
                continue
            seen_tracks.add(track_key)
            state = self.tracks.get(track_key)
            label = detection.get("label", "unknown")
            category = detection.get("category", "unknown")

            if state is not None and (
                state["label"] != label
                or (state["pending_events"] and state["position"] != position)
            ):
                # The speech queue may still contain this track's old label/zone.
                self._forget_track(track_key, state)
                state = None

            if state is None:
                self.tracks[track_key] = {
                    "label": label,
                    "category": category,
                    "priority": detection_priority_score(detection),
                    "position": None,
                    "candidate_position": position,
                    "candidate_frames": 1,
                    "missed_frames": 0,
                    "announced": False,
                    "pending_events": set(),
                }
                continue

            missed_frames = state["missed_frames"]
            state["missed_frames"] = 0
            state["label"] = label
            state["category"] = category
            state["priority"] = detection_priority_score(detection)

            if missed_frames:
                state["candidate_frames"] = 0
                state["candidate_position"] = position

            if not state["announced"]:
                if state["candidate_position"] == position:
                    state["candidate_frames"] += 1
                else:
                    state["candidate_position"] = position
                    state["candidate_frames"] = 1

                if state["candidate_frames"] >= VOICE_TRACK_CONFIRMATION_FRAMES:
                    state["announced"] = True
                    state["position"] = position
                    self._queue_event("new", track_key, state, position)
                continue

            if position == state["position"]:
                state["candidate_position"] = position
                state["candidate_frames"] = 0
                continue

            if state["candidate_position"] == position:
                state["candidate_frames"] += 1
            else:
                state["candidate_position"] = position
                state["candidate_frames"] = 1

            if state["candidate_frames"] >= VOICE_ZONE_CONFIRMATION_FRAMES:
                state["position"] = position
                state["candidate_frames"] = 0
                self._queue_event("moved", track_key, state, position)

        for track_key, state in list(self.tracks.items()):
            if track_key in seen_tracks:
                continue

            state["missed_frames"] += 1

            if state["pending_events"] or state["missed_frames"] > VOICE_TRACK_MEMORY_FRAMES:
                self._forget_track(track_key, state)

    def _forget_track(self, track_key, state):
        for event_key in list(state["pending_events"]):
            event = self.pending_events.get(event_key)

            if event is None:
                continue

            event["track_keys"].discard(track_key)

            if not event["track_keys"]:
                self.pending_events.pop(event_key, None)

        self.tracks.pop(track_key, None)

    def next_event(self):
        if not self.pending_events:
            return None

        event_key, event = min(
            self.pending_events.items(),
            key=lambda item: (
                item[1]["priority"],
                0 if item[1]["kind"] == "new" else 1,
                item[1]["created_at"],
            ),
        )

        count = len(event["track_keys"])
        object_text = format_object(event["label"], count).capitalize()
        position_text = VOICE_POSITION_PHRASES[event["position"]]

        plural = event["label"] in PLURAL_LABELS or (count > 1 and event["label"] != "clothing")
        if event["kind"] == "new":
            verb = "have appeared" if plural else "has appeared"
            message = f"{object_text} {verb} {position_text}."
        else:
            verb = "are" if plural else "is"
            message = f"{object_text} {verb} now {position_text}."

        return event_key, message

    def consume_event(self, event_key):
        event = self.pending_events.pop(event_key, None)

        if event is None:
            return

        for track_key in event["track_keys"]:
            state = self.tracks.get(track_key)

            if state is not None:
                state["pending_events"].discard(event_key)


def describe_scene(detections, max_groups=4):
    if not detections:
        return "I can't clearly identify any objects in the current view."
    return describe_objects(detections, max_groups)


class UncertaintyMonitor:
    def __init__(self):
        self.frame_number = 0
        self.candidates = {}
        self.last_alert_time = float("-inf")
        self.pending_alert = False
        self.pending_track_keys = set()

    def clear(self):
        self.candidates.clear()
        self.pending_alert = False
        self.pending_track_keys.clear()

    @staticmethod
    def _track_key(detection):
        track_id = detection.get("track_id")
        if track_id is not None:
            return ("track", track_id)

        return (
            "fallback",
            detection.get("label", "unknown"),
            detection.get("position", "unknown"),
        )

    @staticmethod
    def _in_forward_zone(detection):
        center_x = detection.get("center_x_ratio")
        bottom = detection.get("bottom_ratio")

        return (
            center_x is not None
            and bottom is not None
            and UNCERTAINTY_CENTER_MIN <= center_x <= UNCERTAINTY_CENTER_MAX
            and bottom >= UNCERTAINTY_BOTTOM_MIN
        )

    def update(
        self,
        detections,
        confirmed_detections,
        confidence_threshold,
        enabled,
    ):
        self.frame_number += 1
        if not enabled:
            self.clear()
            return None

        seen_tracks = set()

        for detection in detections:
            label = detection.get("label", "unknown")
            confidence = detection.get("confidence", 0.0)
            area = detection.get("area_ratio") or 0.0

            if (
                label not in UNCERTAINTY_LABELS
                or confidence < UNCERTAINTY_MIN_CONFIDENCE
                or confidence
                >= min(confidence_threshold, UNCERTAINTY_MAX_CONFIDENCE)
                or area < UNCERTAINTY_MIN_AREA
                or not self._in_forward_zone(detection)
            ):
                continue

            track_key = self._track_key(detection)
            if track_key in seen_tracks:
                continue
            seen_tracks.add(track_key)
            state = self.candidates.setdefault(
                track_key,
                {"frames": 0, "missed_frames": 0, "announced": False},
            )
            state["frames"] += 1
            state["missed_frames"] = 0

        for track_key, state in list(self.candidates.items()):
            if track_key in seen_tracks:
                continue

            state["missed_frames"] += 1
            if state["missed_frames"] > 2:
                self.candidates.pop(track_key, None)

        confirmed_object_in_path = any(
            detection.get("label") in UNCERTAINTY_LABELS
            and self._in_forward_zone(detection)
            for detection in confirmed_detections
        )

        if confirmed_object_in_path:
            self.pending_alert = False
            self.pending_track_keys.clear()
            return None

        if self.pending_alert:
            self.pending_track_keys = {
                track_key
                for track_key in self.pending_track_keys
                if track_key in seen_tracks
            }
            if not self.pending_track_keys:
                self.pending_alert = False
                return None
            return "I may have noticed something in your path, but I'm not certain."

        if time.monotonic() - self.last_alert_time < UNCERTAINTY_COOLDOWN_SECONDS:
            return None

        stable_candidates = {
            track_key
            for track_key, state in self.candidates.items()
            if (
                state["frames"] >= UNCERTAINTY_CONFIRMATION_FRAMES
                and track_key in seen_tracks
                and not state["announced"]
            )
        }

        if not stable_candidates:
            return None

        self.pending_alert = True
        self.pending_track_keys = stable_candidates
        return "I may have noticed something in your path, but I'm not certain."

    def acknowledge_alert(self):
        for track_key in self.pending_track_keys:
            state = self.candidates.get(track_key)
            if state is not None:
                state["announced"] = True

        self.last_alert_time = time.monotonic()
        self.pending_alert = False
        self.pending_track_keys.clear()


def draw_status(frame, lines):
    output = frame.copy()

    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (15, 30 + index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        output,
        "Q quit | D describe | - more detections | = fewer | U uncertain | V voice | S segmentation",
        (15, output.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1,
    )

    return output


def status_lines(
    fps, yolo_ms, device, segmentation_status, voice_status, settings, camera_ready
):
    lines = [
        f"FPS: {fps:.1f}",
        f"YOLO: {yolo_ms:.1f} ms",
        f"Device: {device}",
        f"Segmentation: {segmentation_status}",
        f"Voice: {voice_status}",
        f"Detection sensitivity: {settings.confidence_threshold:.2f}",
        f"Uncertain alerts: {'ON' if settings.uncertainty_alerts else 'OFF'}",
    ]
    if not camera_ready:
        lines.insert(0, "Waiting for a fresh camera frame")
    return lines


def main():
    segmentation_enabled = False
    settings = LiveSettings()

    camera = None
    segmentation_worker = None
    voice = VoiceManager()

    device = get_device()

    print("\nVISIONGUIDE AI LIVE")
    print(f"Device: {device}")
    print(f"Detection sensitivity: {settings.confidence_threshold:.2f}")
    print(f"Uncertain alerts: {'ON' if settings.uncertainty_alerts else 'OFF'}")
    print("Loading YOLO-World...")

    try:
        yolo_model = load_detection_model()
        camera = CameraStream(CAMERA_INDEX)
        segmentation_worker = SegmentationWorker(device)

        print("Camera started.")
        print("Q - quit")
        print("D - describe the current view once")
        print("- - more detections; = - fewer detections")
        print("U - toggle rare uncertain-object alerts")
        print("V - toggle voice")
        print("S - toggle segmentation")

        frame_count = 0
        last_segmentation_frame = -SEGMENTATION_INTERVAL
        segmentation_visible = False
        narrator = SceneEventNarrator()
        uncertainty_monitor = UncertaintyMonitor()
        fps = 0.0
        fps_frames = 0
        fps_started = time.perf_counter()
        yolo_ms = 0.0
        blank_frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        latest_frame = None
        latest_capture_time = None
        classified_detections = []
        shown_frame = None
        shown_lines = None
        shown_segmentation = None

        while True:
            loop_started = time.perf_counter()
            capture = camera.read()
            uncertainty_message = None

            if capture is not None:
                frame, latest_capture_time = capture
                frame_count += 1
                yolo_started = time.perf_counter()
                results = yolo_model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=MODEL_MIN_CONFIDENCE,
                    iou=IOU_THRESHOLD,
                    imgsz=YOLO_IMAGE_SIZE,
                    device=str(device),
                    verbose=False,
                )
                yolo_ms = (time.perf_counter() - yolo_started) * 1000
                model_detections = classify_yolo_result(
                    results[0],
                    yolo_model,
                    image_width=frame.shape[1],
                    image_height=frame.shape[0],
                    confidence_threshold=MODEL_MIN_CONFIDENCE,
                )
                classified_detections = [
                    detection
                    for detection in model_detections
                    if detection["confidence"] >= settings.confidence_threshold
                ]
                if voice.enabled:
                    narrator.update(classified_detections)
                uncertainty_message = uncertainty_monitor.update(
                    model_detections,
                    classified_detections,
                    settings.confidence_threshold,
                    enabled=settings.uncertainty_alerts and voice.enabled,
                )
                latest_frame = draw_classified_detections(frame, classified_detections)

                if (
                    segmentation_enabled
                    and frame_count - last_segmentation_frame >= SEGMENTATION_INTERVAL
                ):
                    segmentation_worker.submit(frame)
                    last_segmentation_frame = frame_count
                fps_frames += 1

            camera_ready = (
                latest_capture_time is not None
                and time.monotonic() - latest_capture_time <= CAMERA_FRAME_MAX_AGE
                and camera.has_fresh_frame()
            )
            if not camera_ready and latest_frame is not None:
                latest_frame = None
                classified_detections = []
                narrator.clear()
                uncertainty_monitor.clear()
                voice.cancel_pending()
                segmentation_worker.clear()
                last_segmentation_frame = frame_count - SEGMENTATION_INTERVAL

            segmentation_image = (
                segmentation_worker.get_result()
                if camera_ready and segmentation_enabled
                else None
            )
            if segmentation_image is not None and segmentation_image is not shown_segmentation:
                cv2.imshow(SEGMENTATION_WINDOW, segmentation_image)
                segmentation_visible = True
            elif segmentation_image is None and segmentation_visible:
                cv2.destroyWindow(SEGMENTATION_WINDOW)
                segmentation_visible = False
            shown_segmentation = segmentation_image

            now = time.perf_counter()

            if now - fps_started >= 1.0:
                fps = fps_frames / (now - fps_started)
                fps_frames = 0
                fps_started = now

            display_frame = latest_frame if camera_ready else blank_frame
            lines = status_lines(
                fps,
                yolo_ms,
                device,
                segmentation_worker.status() if segmentation_enabled else "Off",
                voice.display_status(),
                settings,
                camera_ready,
            )

            if display_frame is not shown_frame or lines != shown_lines:
                cv2.imshow(LIVE_WINDOW, draw_status(display_frame, lines))
                shown_frame = display_frame
                shown_lines = lines

            pending_event = narrator.next_event() if camera_ready and voice.enabled else None

            if pending_event is not None:
                event_key, message = pending_event

                if voice.speak(message):
                    narrator.consume_event(event_key)
            elif camera_ready and uncertainty_message is not None:
                if voice.speak(uncertainty_message, force=True):
                    uncertainty_monitor.acknowledge_alert()

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("d"):
                description = (
                    describe_scene(classified_detections)
                    if camera_ready and camera.has_fresh_frame()
                    else "I can't describe the scene because the camera frame is unavailable."
                )
                print(f"Scene description: {description}")
                voice.speak(description, force=True, interrupt=True)

            elif key == ord("-"):
                if settings.adjust_confidence(-CONFIDENCE_STEP):
                    print(
                        "Detection sensitivity: "
                        f"{settings.confidence_threshold:.2f} "
                        "(more detections)"
                    )

            elif key == ord("="):
                if settings.adjust_confidence(CONFIDENCE_STEP):
                    print(
                        "Detection sensitivity: "
                        f"{settings.confidence_threshold:.2f} "
                        "(fewer detections)"
                    )

            elif key == ord("u"):
                settings.toggle_uncertainty_alerts()
                print(
                    "Uncertain alerts: "
                    f"{'ON' if settings.uncertainty_alerts else 'OFF'}"
                )

            elif key == ord("v"):
                voice.enabled = not voice.enabled
                narrator.clear()
                uncertainty_monitor.clear()

                if not voice.enabled:
                    voice.stop()

                else:
                    voice = VoiceManager()

                print(
                    f"Voice: {'ON' if voice.enabled else 'OFF'}"
                )

            elif key == ord("s"):
                segmentation_enabled = not segmentation_enabled
                segmentation_worker.clear(
                    retry=segmentation_enabled,
                    release_model=not segmentation_enabled,
                )
                last_segmentation_frame = frame_count - SEGMENTATION_INTERVAL

                print(
                    f"Segmentation: "
                    f"{'ON' if segmentation_enabled else 'OFF'}"
                )

            elapsed = time.perf_counter() - loop_started
            delay = (1.0 / TARGET_FPS) - elapsed

            if delay > 0:
                time.sleep(delay)

    finally:
        voice.stop()

        if camera is not None:
            camera.stop()

        if segmentation_worker is not None:
            segmentation_worker.stop()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
