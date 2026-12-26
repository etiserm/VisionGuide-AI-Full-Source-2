# VisionGuide for iPhone

This native iOS app keeps camera analysis and speech on the iPhone. It provides
a live camera preview, large accessible controls, on-demand scene descriptions,
prioritized spoken events, adjustable sensitivity, and rare uncertainty alerts.
The open-vocabulary detector includes both street-safety prompts and common
household items such as furniture, kitchenware, appliances, electronics and
bathroom objects.

## Prepare the Core ML model

Xcode automatically includes `ios/VisionGuide/Models/VisionGuide.mlmodelc` when
it is present. If you downloaded the local archive with the compiled model,
open the Xcode project and run it. A GitHub checkout contains the label list.
Use the exporter to prepare its model before testing recognition. Re-export
the model whenever you change `VisionGuide/Models/VisionGuideClasses.json`.

From the project root, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "ultralytics>=8.4.0" "coremltools>=9.0" "numpy<=2.3.5"
python ios/tools/export_coreml_model.py
```

The script downloads the exportable `yolov8s-worldv2.pt` checkpoint, saves the
editable `VisionGuide.mlpackage`, compiles it for iOS as `VisionGuide.mlmodelc`,
and updates the matching class-label list. The export keeps lower-confidence
candidates so the sensitivity control and rare uncertainty alerts can work.

## Run on an iPhone

Open `ios/VisionGuide/VisionGuide.xcodeproj` in Xcode, select the VisionGuide
target, choose a signing team, connect an iPhone, and press Run. Camera access
is requested by iOS the first time the app starts.

When the app opens, it speaks a short guide. The upper-left and upper-right
buttons raise and lower speech volume. The lower-left button selects the best
installed female English voice; the lower-right selects the best installed
male English voice. Tapping either plays a sample. These preferences are
saved on the iPhone.

Activate the camera button to start the camera and get the first description
as soon as recognition is ready. Activate the same button again for a new
description. With VoiceOver on, focus **Camera** and double-tap anywhere.
You can also double-tap with two fingers from within the app. VoiceOver reads
the result, and the text stays available on screen. **Stop camera** turns the
camera off. **Repeat last description** reads the previous result without
a new capture.

Manual descriptions prioritize scores of 0.40 or higher. If only weaker
matches clear your threshold, the app says “Possibly” and names the top
candidate without estimating a distance. If nothing clears the threshold,
it says it cannot clearly identify an object.

**Start auto descriptions** starts a session that describes changes in the
type, location or count of the main objects in view. The app waits for the scene to stabilize
and leaves at least eight seconds between automatic descriptions. **Stop auto
descriptions** turns off this mode and leaves the camera running. Stopping or
pausing the camera, or leaving the app, ends the session.

**More settings**
contains the detection threshold and optional automatic announcements, rare
uncertainty alerts, and approximate step estimates. These options start off.

## Make the English voice more natural

`SpeechController` offers exactly two choices: the best installed female
English voice and the best installed male English voice. It prefers Premium,
then Enhanced, then Standard quality. A voice button plays a sample when its
voice is installed and gives setup instructions when it is missing. The iPhone
remembers the selected voice.

For the most natural sound, download an Enhanced or Premium English voice for each gender in
**Settings → Accessibility → Read & Speak → Voices → English**. The app shows
the active voice and its quality at the bottom of the screen. On older iOS
versions, the menu may be called **Spoken Content**.

Speech uses iOS playback audio so it can be heard when the ringer/silent switch
is on. The app ducks other audio while speaking, then releases the audio session.
The status line under the camera status shows whether a voice is starting,
speaking, muted or unavailable.

The preview runs at VGA resolution. In manual mode the model analyzes a fresh
frame when a description is requested. Automatic modes analyze up to four frames
per second and drop late frames. A manual request can skip the wait between
automatic frames. The camera delivers the result directly when analysis finishes.
Core ML loads when the camera starts and is released when it stops. The app does
not save or upload camera frames.

For supported object classes, descriptions may include a broad step range. It is
estimated from the back camera's horizontal field of view and a typical real-
world object height. Small, clipped, uncertain, or unsupported detections have
no distance estimate. Object sizes and walking step lengths vary, so use this
as an extra cue rather than a measurement.

## Current scope

The iPhone build starts with live object detection and speech. Descriptions of
all detected classes, including household items, are spoken when requested.
Automatic speech is reserved for stable priority classes so ordinary furniture
and home items do not trigger constant announcements.
The desktop Mask2Former window is a visualization in `live_camera.py`; it does
not drive that script's spoken object events. Segmentation can be considered
after the Core ML detector is profiled on the target iPhone.

The exported model uses the Ultralytics YOLO-World v2 checkpoint and its
license should be reviewed before distributing the app.
