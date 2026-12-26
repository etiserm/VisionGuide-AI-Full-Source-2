# Experiments and evidence

## What is present

The repository contains `PyCharm/VisionGuide-Python/research/results/baseline_experiment.csv`, an exploratory artifact rather than a representative benchmark or validated dataset. Demonstration images and generated visualizations were omitted pending sharing-rights review.

## What is not established

The repository does not establish general precision/recall, obstacle-detection coverage, end-to-end latency, comparative FPS across devices, usability, or safety. A small number of demonstration scenes cannot support such claims. Do not quote a best observed frame rate as general performance.

## How to report future measurements

For reproducible measurements, record the device and OS, code revision, model and version, input resolution, confidence threshold, lighting, distance, scene density, camera motion, warm-up, run duration, and sample count. Report median and distribution (for example, p5–p95), not only the best value. Measure capture-to-speech latency separately from inference and TTS. Calculate precision/recall only against a clearly described, labeled dataset and explicit classes.

Usability feedback should report the procedure and participant count without exposing identifying information. Follow [Safety and privacy](SAFETY_AND_PRIVACY.md); do not ask participants to rely on VisionGuide to avoid hazards.

## First checks on a phone

1. Enable VoiceOver or TalkBack and open the app. Leave the screen untouched to check that the camera stays off. Find the primary description control by screen reader focus and activate it with a double-tap anywhere. Allow camera access when prompted. Check that the first description is read without a second activation. Activate the same control again, then find and activate **Stop camera**. On iOS, also try the VoiceOver two-finger double-tap. Repeat with a large text size.
2. With the phone stationary, frame one household item. After the camera is ready, request a description. Check what is spoken and displayed. Move the camera to a different item and request another description. Repeat after pausing and resuming analysis.
3. Stop the camera while a description is pending. Check that the old description is cleared and is not spoken after the camera stops. Reopen the camera and request another description.
4. With English voices installed, request a description and play both voice samples in airplane mode. Record the selected voice names, whether speech starts, and any setup message.
5. Repeat the description task on a fixed set of household scenes with recorded lighting and object positions. Include scenes with no expected object. Record misses, false detections, wrong labels and the time from the tap to the first audible word. Repeat each case under the same conditions before comparing builds.

Record the app build and device in each result. Leave unexecuted cases marked as not tested.

## Automatic descriptions

1. Leave a cup in view, activate **Start auto descriptions**, and wait for the first description. Keep the camera still for 15 seconds and count any repeated descriptions.
2. Move the camera briefly past another object, then hold it on a different group of objects. Record which changes triggered speech, whether speech repeated, and the time between announcements.
3. Request a manual description and verify that it takes precedence over automatic speech. Then stop automatic descriptions and verify that the camera can still describe a new view on demand.
4. Pause or stop the camera, or send the app to the background, and check that automatic descriptions stay off on return. Repeat the flow with VoiceOver or TalkBack enabled.
