"""Offline tests for still images and the live camera. Run with python -m unittest test_visionguide."""
import os
import sys
import threading
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "0")

import numpy as np

import detect
import live_camera as live
from perception.object_classifier import get_category


class StillTests(unittest.TestCase):
    def test_prompt_cache_must_match_values_and_label_order(self):
        labels = detect.YOLO_CLASSES
        vector = np.zeros((1, len(labels), 512), dtype=np.float32)
        vector[:, :, 0] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = detect.Path(folder) / "prompts.npz"
            self.assertIsNone(detect.load_prompts(path))
            path.write_bytes(b"partial file")
            self.assertIsNone(detect.load_prompts(path))
            np.savez(path, labels=labels, features=vector)
            self.assertEqual(detect.load_prompts(path).shape, vector.shape)
            np.savez(path, labels=labels[::-1], features=vector)
            self.assertIsNone(detect.load_prompts(path))
            vector[0, 0, 0] = np.nan
            np.savez(path, labels=labels, features=vector)
            self.assertIsNone(detect.load_prompts(path))

    def test_uncertain_objects_do_not_displace_a_clear_description(self):
        person = {"label": "person", "confidence": .72, "position": "left"}
        guess = {"label": "bus", "confidence": .32, "position": "right"}
        for describe in (detect.describe_objects, live.describe_scene):
            self.assertEqual(describe([guess]), "Possibly a bus on the right.")
            self.assertEqual(describe([guess, person, person]), "I can see 2 people on the left.")

    def test_all_prompts_have_categories(self):
        unknown = [name for name in detect.YOLO_CLASSES if get_category(name) == "unknown"]
        self.assertEqual(unknown, [])

    def test_empty_masks_do_not_crash_or_color_the_image(self):
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        expected = detect.add_analysis_boundary(image)
        for result in (
            detect.create_mask_visualization(image, mask, (0, 165, 255)),
            detect.create_free_space_visualization(image, mask, mask),
            detect.create_combined_visualization(image, mask, []),
        ):
            np.testing.assert_array_equal(result, expected)

    def test_mask_preserves_nonempty_pixels_and_original_image(self):
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        sidewalk = np.zeros(image.shape[:2], dtype=np.uint8)
        sidewalk[-1, -1] = 255
        out = detect.create_free_space_visualization(image, sidewalk, np.zeros_like(sidewalk))
        self.assertGreater(out[-1, -1, 2], 0)
        self.assertFalse(image.any())

    def test_tiny_image_does_not_divide_by_zero(self):
        m = np.full((2, 2), 255, dtype=np.uint8)
        results = detect.analyze_sidewalk(m, m, m)
        self.assertEqual(results["left"]["sidewalk"], 0)
        self.assertEqual(results["right"]["sidewalk"], 100)

    def test_segmentation_unavailable_keeps_detection_and_voice(self):
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=None)]
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        with (
            patch.object(sys, "argv", ["detect.py", "sample.jpg"]),
            patch.object(detect.Path, "is_file", return_value=True),
            patch.object(detect.Path, "mkdir"),
            patch.object(detect.cv2, "imread", return_value=image),
            patch.object(detect.cv2, "imwrite", return_value=True) as write,
            patch.object(detect, "get_device", return_value="cpu"),
            patch.object(detect, "load_detection_model", return_value=model),
            patch.object(detect, "load_segmentation_model", side_effect=OSError("offline")),
            patch.object(detect, "speak_text") as speak,
            patch("builtins.print"),
        ):
            detect.main()
            write.assert_called_once()
            self.assertTrue(write.call_args.args[0].endswith("sample_detected.jpg"))
            speak.assert_called_once_with("No objects detected.")

    def test_system_speech_fallback_when_neural_synthesis_is_unavailable(self):
        with (
            patch.dict(os.environ, {"VISIONGUIDE_OFFLINE_VOICE": "0"}),
            patch.dict(sys.modules, {"edge_tts": None}),
            patch.object(detect.subprocess, "run") as run,
            patch("builtins.print"),
        ):
            detect.speak_text("A bus.")
            run.assert_called_once_with(["/usr/bin/say", "A bus."], check=True)

    def test_offline_voice_bypasses_network_for_image_and_camera(self):
        online = Mock()
        with (
            patch.dict(os.environ, {"VISIONGUIDE_OFFLINE_VOICE": "1"}),
            patch.dict(sys.modules, {"edge_tts": online}),
            patch.object(detect.subprocess, "run") as run,
            patch.object(live.VoiceManager, "_play") as play,
        ):
            detect.speak_text("A bus.")
            run.assert_called_once_with(["/usr/bin/say", "A bus."], check=True)
            voice = live.VoiceManager()
            try:
                voice._speak_message("A person.", voice.generation)
                play.assert_called_once_with(["/usr/bin/say", "A person."], voice.generation)
                online.Communicate.assert_not_called()
            finally:
                voice.stop()

    def test_plural_object_names(self):
        self.assertEqual(detect.format_object("shoes", 1), "shoes")
        self.assertEqual(detect.format_object("box", 2), "2 boxes")
        self.assertEqual(detect.format_object("glass", 2), "2 glasses")


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.narrator = live.SceneEventNarrator()
        self.person = {"label": "person", "track_id": 1, "position": "left"}

    def confirm(self, *detections):
        for _ in range(live.VOICE_TRACK_CONFIRMATION_FRAMES):
            self.narrator.update(detections)

    def test_disappeared_track_removed_from_pending_count(self):
        self.confirm(self.person, dict(self.person, track_id=2))
        self.assertIn("2 people", self.narrator.next_event()[1])
        self.narrator.update([self.person])
        self.assertIn("A person", self.narrator.next_event()[1])
        self.narrator.update([])
        self.assertIsNone(self.narrator.next_event())

    def test_changed_label_or_position_invalidates_queued_event(self):
        self.confirm(self.person)
        right = dict(self.person, position="right")
        self.narrator.update([right])
        self.assertIsNone(self.narrator.next_event())
        self.confirm(right)
        self.assertIn("right", self.narrator.next_event()[1])
        stairs = dict(right, label="stairs")
        self.narrator.update([stairs])
        self.assertIsNone(self.narrator.next_event())
        self.confirm(stairs)
        self.assertIn("Stairs have appeared", self.narrator.next_event()[1])

    def test_delivered_track_does_not_repeat_after_one_missed_frame(self):
        self.confirm(self.person)
        key, _ = self.narrator.next_event()
        self.narrator.consume_event(key)
        self.narrator.update([])
        self.confirm(self.person)
        self.assertIsNone(self.narrator.next_event())

    def test_duplicate_untracked_boxes_cannot_confirm_in_one_frame(self):
        item = dict(self.person, track_id=None)
        self.narrator.update([item] * live.VOICE_TRACK_CONFIRMATION_FRAMES)
        self.assertIsNone(self.narrator.next_event())

    def test_uncertainty_needs_fresh_distinct_frames_while_enabled(self):
        monitor = live.UncertaintyMonitor()
        item = dict(self.person, track_id=None, confidence=0.2, area_ratio=0.2,
                    center_x_ratio=0.5, bottom_ratio=0.9)
        n = live.UNCERTAINTY_CONFIRMATION_FRAMES
        for _ in range(n):
            self.assertIsNone(monitor.update([item], [], 0.3, False))
        for _ in range(n - 1):
            self.assertIsNone(monitor.update([item] * n, [], 0.3, True))
        self.assertIsNotNone(monitor.update([item], [], 0.3, True))
        self.assertIsNone(monitor.update([], [], 0.3, True))

    def test_camera_is_released_once_by_reader(self):
        fake = Mock()
        fake.read.return_value = (False, None)
        with patch.object(live.cv2, "VideoCapture", return_value=fake):
            camera = live.CameraStream()
            camera.stop()
            camera.stop()
            fake.release.assert_called_once()

    def test_synthesizing_speech_blocks_auto_queue_but_allows_manual_override(self):
        started = threading.Event()
        finish = threading.Event()

        def fake_synthesis(message, generation):
            started.set()
            finish.wait(timeout=2)

        with patch.object(live.VoiceManager, "_speak_message", side_effect=fake_synthesis):
            voice = live.VoiceManager()
            try:
                self.assertTrue(voice.speak("Snapshot", force=True))
                self.assertTrue(started.wait(timeout=1))
                self.assertFalse(voice.speak("Automatic alert", force=True))
                self.assertTrue(voice.speak("New snapshot", force=True, interrupt=True))
            finally:
                finish.set()
                voice.stop()


if __name__ == "__main__":
    unittest.main()
