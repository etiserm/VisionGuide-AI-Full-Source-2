# VisionGuide AI for Android

This is a native Android Studio project for the VisionGuide iPhone prototype. It
uses 93 YOLO-World object prompts with ONNX Runtime Android. The local Build 6 archive includes the ONNX model. GitHub checkouts omit it while redistribution terms are being reviewed.

## Open and run

1. Install Android Studio, Android SDK for API 36 and a JDK 21. Gradle uses
   JDK 21 for its daemon, even when Android Studio starts with a newer JDK.
   The app still targets Java 17 bytecode.
2. Extract the archive, open the `VisionGuide-AI-Android` folder in Android
   Studio, and allow Gradle to sync.
3. If missing, prepare `visionguide.onnx` in `app/src/main/assets/` as described below.
4. Connect an Android phone, select it in the run-device menu, and press **Run**.
5. Allow camera access. The app analyzes images locally on the phone and does not
   save or upload camera frames.

After the camera opens, the app prepares its ONNX session on the analysis
thread. It maps the uncompressed model directly from the APK and releases
the session when the camera pauses or stops. With automatic features off,
the camera displays its preview while recognition runs only on request.
Automatic analysis is capped at 2.5 frames per second, and a manual request
can bypass that interval for its first attempt. CameraX keeps only the newest
pending frame, and ONNX Runtime uses two threads for its operators.

## Features

- **Describe view** starts the rear camera and describes the next analyzed frame.
  Use the same button again for a new description or **Stop camera** to end the session.
  Tapping the preview also requests a description. **Repeat last description**
  reads the existing result without capturing a new frame.
- Manual descriptions prioritize detections scoring at least 0.40. With only
  weaker matches above the selected threshold, the app reports the best one
  as a possibility and omits the distance.
- With TalkBack, **Describe view** comes first in swipe navigation and the app
  announces results through TalkBack. Otherwise the app speaks with the selected voice.
- **Start auto describe** starts the camera if needed and announces a stable view,
  then changes in object type, location or count. It waits for at least three matching
  samples over 0.6 seconds and at least eight seconds between updates. **Stop auto describe**
  leaves the camera running. Auto describe is off each time the app opens, does
  not use step estimates, and stops when the camera is paused or stopped or the
  app goes into the background.
- English speech output with female and male voice choices where the installed
  Android text-to-speech engine identifies voices by gender.
- Adjustable speech volume and recognition confidence threshold.
- Optional important-object announcements with a cooldown. They are off by
  default and do not interrupt a requested description.
- Automatic warnings require the same important object in three analyzed frames
  and at least 45% confidence; a higher sensitivity setting raises that bar.
- Optional step ranges for supported objects, off by default and derived from the detected box,
  camera focal length and typical object sizes. No distance is spoken when the
  camera information or detection is insufficient. The estimate is not a
  measurement and can be wrong.
- Beige background, large charcoal buttons, pause/resume and stop controls.
- Camera errors and repeated inference errors stop cleanly and can be retried.
  Camera permission denial includes a shortcut to Android app settings.
- Voice instructions wait for text-to-speech initialization instead of being
  dropped, and speech is routed as accessibility output.

Android text-to-speech engines label voices differently. If the phone does not
identify separate male and female offline English voices, both buttons may
select the same installed English voice and the app explains this. Scene
descriptions are still available as text without an installed English voice.

## Prepare the object model

If `app/src/main/assets/visionguide.onnx` is missing, use the matching `classes.json` and run the exporter from the Android project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "ultralytics>=8.4.0" "onnx>=1.17" "onnxslim>=0.1"
python tools/export_onnx_model.py
```

The exporter downloads the YOLO-World v2 checkpoint, sets the 93 classes from
`classes.json`, and writes a fixed 640 × 640 ONNX model with embedded NMS. Check
the upstream model and Ultralytics license terms before publishing or
distributing this prototype.

## Build notes

The project uses Android Gradle Plugin 8.13.2, Kotlin 2.2.20, CameraX 1.6.2,
Compose BOM 2026.06.01 and ONNX Runtime Android 1.31.1. Minimum Android version
is API 26. Build a debug APK with `./gradlew assembleDebug` after installing the
Android SDK and preparing the model.
