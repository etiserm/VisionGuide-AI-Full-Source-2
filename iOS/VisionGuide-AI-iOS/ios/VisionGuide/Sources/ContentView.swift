import AVFoundation
import SwiftUI

private enum VisionGuidePalette {
    static let background = Color(red: 0.96, green: 0.94, blue: 0.90)
    static let surface = Color(red: 0.90, green: 0.87, blue: 0.81)
    static let charcoal = Color(red: 0.22, green: 0.23, blue: 0.24)
    static let text = Color(red: 0.18, green: 0.19, blue: 0.20)
}

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openURL) private var openURL
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @Environment(\.accessibilityVoiceOverEnabled) private var voiceOverEnabled
    @AccessibilityFocusState(for: .voiceOver) private var cameraActionFocused: Bool
    @StateObject private var camera = CameraManager()
    @StateObject private var speech = SpeechController()
    @State private var hasPlacedCameraFocus = false
    @State private var firstDescriptionPending = false
    @State private var autoStartDescriptionPending = false
    @State private var hasScheduledInstructions = false
    @State private var instructionTask: Task<Void, Never>?
    @State private var isSettingsExpanded = false
    @State private var descriptionTask: Task<Void, Never>?
    @State private var lastDescription: String?
    @State private var automaticQuietUntil: TimeInterval = 0
    @State private var showCameraSettings = false

    private var cameraReady: Bool { camera.isCameraRunning && camera.modelAvailable }
    private var controlsInScrollView: Bool { voiceOverEnabled || dynamicTypeSize.isAccessibilitySize }

    private var sensitivityBinding: Binding<Double> {
        Binding(
            get: { camera.sensitivity },
            set: { camera.sensitivity = $0 }
        )
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 12) {
                header
                centerCameraAction
                if camera.isCameraRunning || camera.isStartingCamera {
                    stopCameraButton
                }
                handsFreeButton
                if showCameraSettings {
                    Button("Open camera settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                    }
                    .buttonStyle(.bordered)
                    .frame(minHeight: 48)
                }
                if let description = descriptionTask != nil ? "Waiting for a fresh camera frame…" : lastDescription {
                    Text(description)
                        .font(.body)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(VisionGuidePalette.surface, in: RoundedRectangle(cornerRadius: 16))
                    if camera.isCameraRunning && descriptionTask == nil {
                        Button {
                            announce(description)
                        } label: {
                            Label("Repeat last description", systemImage: "repeat")
                                .font(.headline)
                                .padding(.horizontal, 12)
                                .frame(maxWidth: .infinity, minHeight: 54)
                                .foregroundStyle(.white)
                                .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 18))
                        }
                        .buttonStyle(.plain)
                        .accessibilityHint("Reads the previous result without taking a new image.")
                    }
                }
                recognitionStatus
                speechOutputStatus
                quickActions
                if controlsInScrollView {
                    volumeHotkeys
                    voiceHotkeys
                }
                if let voiceSetupHint = speech.voiceSetupHint {
                    Text(voiceSetupHint)
                        .font(.caption)
                        .foregroundStyle(VisionGuidePalette.text.opacity(0.82))
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                }
                settingsDisclosure
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            if !controlsInScrollView {
                volumeHotkeys
                    .padding(.horizontal, 10)
                    .padding(.top, 4)
            }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !controlsInScrollView {
                voiceHotkeys
                    .padding(.horizontal, 10)
                    .padding(.bottom, 4)
            }
        }
        .preferredColorScheme(.light)
        .foregroundStyle(VisionGuidePalette.text)
        .background(VisionGuidePalette.background.ignoresSafeArea())
        .accessibilityElement(children: .contain)
        .accessibilityAction(.magicTap, performCameraAction)
        .task(id: voiceOverEnabled && scenePhase == .active) {
            guard voiceOverEnabled, scenePhase == .active, !hasPlacedCameraFocus else { return }
            cancelPendingInstructions()
            speech.stop()
            do {
                try await Task.sleep(for: .milliseconds(250))
            } catch {
                return
            }
            guard !Task.isCancelled else { return }
            hasPlacedCameraFocus = true
            cameraActionFocused = true
        }
        .onAppear {
            camera.onFailure = { message in
                firstDescriptionPending = false
                cancelDescription()
                speech.stop()
                lastDescription = message
                if UIApplication.shared.applicationState == .active { announce(message) }
            }
            camera.onEvent = { message in
                speakAutomatically(message)
            }
            camera.onHandsFreeDescription = { message in
                guard !firstDescriptionPending, descriptionTask == nil, UIApplication.shared.applicationState == .active else {
                    return false
                }
                guard ProcessInfo.processInfo.systemUptime >= automaticQuietUntil else { return false }
                if UIAccessibility.isVoiceOverRunning || speech.isEnabled {
                    // A missing voice must not hide the visible result.
                    if !speakAutomatically(message) && speech.isBusy { return false }
                }
                lastDescription = message
                return true
            }
            scheduleInstructions()
        }
        .onChange(of: cameraReady) { _, _ in
            handleFirstDescription()
        }
        .onChange(of: camera.statusMessage) { _, _ in
            handleFirstDescription()
        }
        .onChange(of: voiceOverEnabled) { _, isEnabled in
            if !isEnabled {
                hasPlacedCameraFocus = false
                scheduleInstructions()
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                speech.refreshVoices()
                showCameraSettings = AVCaptureDevice.authorizationStatus(for: .video) == .denied
                scheduleInstructions()
                handleFirstDescription()
            } else {
                cancelPendingInstructions()
                cancelDescription()
                speech.stop()
                if phase == .background {
                    stopCamera()
                } else if camera.handsFreeEnabled && !camera.isStartingCamera {
                    camera.setHandsFreeEnabled(false)
                }
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification).receive(on: RunLoop.main)) { note in
            if let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
               type == AVAudioSession.InterruptionType.began.rawValue {
                speech.stop()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVSpeechSynthesizer.availableVoicesDidChangeNotification).receive(on: RunLoop.main)) { _ in
            speech.refreshVoices()
        }
        .onDisappear {
            cancelPendingInstructions()
            stopCamera()
            camera.onFailure = nil
            camera.onEvent = nil
            camera.onHandsFreeDescription = nil
        }
    }

    private var header: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 2) {
                Text("VisionGuide")
                    .font(.title2.bold())
                Text(camera.isStartingCamera ? "Starting camera…" : camera.statusMessage)
                    .font(.caption)
                    .foregroundStyle(VisionGuidePalette.text.opacity(0.82))
                    .accessibilityLabel("Camera status: \(camera.statusMessage)")
            }
            Spacer()
            Circle()
                .fill(camera.isCameraRunning ? Color.green : (camera.isStartingCamera ? Color.yellow : Color.orange))
                .frame(width: 12, height: 12)
                .accessibilityHidden(true)
        }
        .padding(.horizontal, 2)
    }

    private var centerCameraAction: some View {
        Button(action: performCameraAction) {
            VStack(spacing: 16) {
                if !camera.isCameraRunning {
                    Image(systemName: camera.isStartingCamera ? "camera.aperture" : "camera.fill")
                        .font(.system(size: 46))
                        .accessibilityHidden(true)
                }
                Text(cameraActionTitle)
                    .font(.title3.bold())
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(20)
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 270, alignment: camera.isCameraRunning ? .bottom : .center)
            .background {
                if camera.isCameraRunning {
                    CameraPreview(session: camera.session)
                        .overlay(alignment: .bottom) {
                            LinearGradient(colors: [.clear, .black.opacity(0.9)], startPoint: .top, endPoint: .bottom)
                        }
                        .accessibilityHidden(true)
                } else {
                    VisionGuidePalette.charcoal
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 24))
            .overlay {
                RoundedRectangle(cornerRadius: 24)
                    .strokeBorder(VisionGuidePalette.charcoal.opacity(0.16), lineWidth: 1)
            }
            .contentShape(RoundedRectangle(cornerRadius: 24))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Camera")
        .accessibilityInputLabels([Text("Camera"), Text("Describe view"), Text("Start camera and describe")])
        .accessibilityValue(cameraActionStatus)
        .accessibilityHint(camera.isCameraRunning
            ? "Gets a new description. You can also double-tap with two fingers."
            : "Starts the camera and reads the first description. You can also double-tap with two fingers.")
        .accessibilityFocused($cameraActionFocused)
        .accessibilitySortPriority(2)
        .accessibilityAction(.magicTap, performCameraAction)
    }

    private var cameraActionTitle: String {
        if camera.isStartingCamera || camera.isModelLoading { return "Starting camera…" }
        if !camera.isCameraRunning { return "Start camera and describe" }
        if descriptionTask != nil { return "Describing view…" }
        return camera.isPaused ? "Resume and describe" : "Describe view"
    }

    private var cameraActionStatus: String {
        if camera.isStartingCamera || camera.isModelLoading { return "Starting" }
        if !camera.isCameraRunning { return "Off" }
        if camera.isPaused { return "Paused" }
        if !camera.modelAvailable { return "Recognition unavailable" }
        if descriptionTask != nil { return "Describing" }
        return "Ready to describe"
    }

    private var stopCameraButton: some View {
        Button {
            stopCamera()
            if voiceOverEnabled {
                cameraActionFocused = true
            } else {
                announce("Camera is off.")
            }
        } label: {
            Label("Stop camera", systemImage: "video.slash")
                .font(.headline.weight(.semibold))
                .frame(maxWidth: .infinity, minHeight: 54)
                .foregroundStyle(.white)
                .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 18))
        }
        .buttonStyle(.plain)
        .accessibilitySortPriority(1)
    }

    private var handsFreeButton: some View {
        Button(action: toggleHandsFree) {
            Label(
                camera.handsFreeEnabled ? "Stop auto descriptions" : "Start auto descriptions",
                systemImage: camera.handsFreeEnabled ? "speaker.slash" : "waveform"
            )
            .font(.headline.weight(.semibold))
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, minHeight: 54)
            .foregroundStyle(.white)
            .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 18))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Automatic descriptions")
        .accessibilityValue(camera.handsFreeEnabled ? "On" : "Off")
        .accessibilityInputLabels([Text("Start auto descriptions"), Text("Stop auto descriptions")])
        .accessibilityHint(camera.handsFreeEnabled
            ? "Stops describing changes while leaving the camera on."
            : "Starts the camera if needed and describes changes in view.")
        .accessibilitySortPriority(0.5)
    }

    private var recognitionStatus: some View {
        Group {
            if camera.isModelLoading || (camera.isCameraRunning && !camera.modelAvailable) {
                Text(camera.modelMessage)
                    .foregroundStyle(.orange)
                    .accessibilityLabel("Recognition model status: \(camera.modelMessage)")
            }
        }
        .font(.footnote)
        .multilineTextAlignment(.center)
    }

    private var quickActions: some View {
        let layout = dynamicTypeSize.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: 10)) : AnyLayout(HStackLayout(spacing: 10))
        return layout {
            Button {
                cancelPendingInstructions()
                if voiceOverEnabled {
                    announce("Focus Camera and double-tap anywhere to describe the view. You can also double-tap with two fingers. Activate Automatic descriptions to hear changes without tapping again. Activate Stop Camera when you are done.")
                } else {
                    speech.speakInstructions()
                }
            } label: {
                Label("Repeat guide", systemImage: "speaker.wave.2")
                    .font(.headline.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 62)
                    .foregroundStyle(.white)
                    .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 18))
            }
            .buttonStyle(.plain)
            .accessibilityHint("Repeats the camera and voice instructions")

            Button {
                cancelPendingInstructions()
                speech.toggle(announce: !voiceOverEnabled)
            } label: {
                Label(speech.isEnabled ? "Mute voice" : "Enable voice",
                      systemImage: speech.isEnabled ? "speaker.slash" : "speaker.wave.2")
                    .font(.headline.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 62)
                    .foregroundStyle(.white)
                    .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 18))
            }
            .buttonStyle(.plain)
            .accessibilityHint("Turns the app voice on or off. VoiceOver can still read descriptions.")
        }
    }

    private var speechOutputStatus: some View {
        let hasAudioError = speech.audioStatus.hasPrefix("Audio could not")
            || speech.audioStatus.hasPrefix("No English voice")

        return Label(
            speech.audioStatus,
            systemImage: hasAudioError ? "exclamationmark.triangle.fill" : "waveform"
        )
        .font(.footnote)
        .foregroundStyle(hasAudioError ? Color(red: 0.62, green: 0.21, blue: 0.03) : VisionGuidePalette.text.opacity(0.82))
        .multilineTextAlignment(.center)
        .accessibilityLabel("Speech output status: \(speech.audioStatus)")
    }

    private var settingsDisclosure: some View {
        DisclosureGroup("More settings", isExpanded: $isSettingsExpanded) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Detection threshold")
                    Spacer()
                    Text(String(format: "%.2f", camera.sensitivity))
                        .monospacedDigit()
                }
                Slider(value: sensitivityBinding, in: 0.20...0.50, step: 0.05)
                    .tint(VisionGuidePalette.charcoal)
                    .accessibilityLabel("Detection threshold")
                    .accessibilityHint("A higher threshold filters out more uncertain detections")

                Text("Higher values filter out more uncertain detections.")
                    .font(.caption)
                    .foregroundStyle(VisionGuidePalette.text.opacity(0.82))

                Toggle("Automatic object announcements", isOn: $camera.automaticAnnouncementsEnabled)
                    .tint(VisionGuidePalette.charcoal)

                Toggle("Rare uncertain-object alerts", isOn: $camera.uncertaintyAlertsEnabled)
                    .tint(VisionGuidePalette.charcoal)
                    .accessibilityHint("Only speaks after a possible object remains in view")

                Toggle("Approximate distance in steps", isOn: $camera.distanceEstimatesEnabled)
                    .tint(VisionGuidePalette.charcoal)
                    .accessibilityHint("Estimates distance using typical object sizes and step length")
                if camera.distanceEstimatesEnabled {
                    Text("Step estimates use typical object sizes and a fixed step length.")
                        .font(.caption)
                        .foregroundStyle(VisionGuidePalette.text.opacity(0.82))
                }

                if camera.isCameraRunning {
                    Button {
                        cancelDescription()
                        speech.stop()
                        camera.togglePause()
                    } label: {
                        Label(camera.isPaused ? "Resume analysis" : "Pause analysis",
                              systemImage: camera.isPaused ? "play.fill" : "pause.fill")
                    }
                    .accessibilityHint("Stops or resumes live camera analysis; preview remains visible")
                }
            }
            .padding(.top, 8)
        }
        .font(.subheadline.weight(.semibold))
        .padding(12)
        .background(VisionGuidePalette.surface, in: RoundedRectangle(cornerRadius: 16))
    }

    private var hotkeyLayout: AnyLayout {
        dynamicTypeSize.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: 8)) : AnyLayout(HStackLayout(spacing: 8))
    }

    private var volumeHotkeys: some View {
        hotkeyLayout {
            Button {
                cancelPendingInstructions()
                speech.adjustVolume(by: 0.1, announce: !voiceOverEnabled)
                if voiceOverEnabled { announce("Volume \(Int((speech.volume * 100).rounded())) percent.") }
            } label: {
                hotkeyLabel("Volume +", symbol: "speaker.wave.3.fill")
            }
            .accessibilityLabel("Increase speech volume")
            .accessibilityHint("Raises spoken audio volume")

            Spacer(minLength: 2)

            Text("\(Int((speech.volume * 100).rounded()))%")
                .font(.footnote.bold())
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .accessibilityLabel("Speech volume \(Int((speech.volume * 100).rounded())) percent")

            Spacer(minLength: 2)

            Button {
                cancelPendingInstructions()
                speech.adjustVolume(by: -0.1, announce: !voiceOverEnabled)
                if voiceOverEnabled { announce("Volume \(Int((speech.volume * 100).rounded())) percent.") }
            } label: {
                hotkeyLabel("Volume −", symbol: "speaker.wave.1.fill")
            }
            .accessibilityLabel("Decrease speech volume")
            .accessibilityHint("Lowers spoken audio volume")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(VisionGuidePalette.surface, in: RoundedRectangle(cornerRadius: 20))
    }

    private var voiceHotkeys: some View {
        hotkeyLayout {
            Button {
                cancelPendingInstructions()
                speech.selectFemaleVoice()
            } label: {
                hotkeyLabel("Female", symbol: "person.crop.circle")
            }
            .accessibilityLabel("Choose female voice")
            .accessibilityHint("Plays a sample of the best installed female English voice")

            Spacer(minLength: 2)

            VStack(spacing: 2) {
                Text(speech.voiceName)
                    .font(.caption.bold())
                Text(speech.voiceQuality)
                    .font(.caption2)
            }
            .frame(minWidth: 74)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Current voice: \(speech.voiceName), \(speech.voiceQuality)")

            Spacer(minLength: 2)

            Button {
                cancelPendingInstructions()
                speech.selectMaleVoice()
            } label: {
                hotkeyLabel("Male", symbol: "person.crop.circle")
            }
            .accessibilityLabel("Choose male voice")
            .accessibilityHint("Plays a sample of the best installed male English voice")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(VisionGuidePalette.surface, in: RoundedRectangle(cornerRadius: 20))
    }

    private func hotkeyLabel(_ title: String, symbol: String) -> some View {
        Label(title, systemImage: symbol)
            .font(.subheadline.bold())
            .lineLimit(dynamicTypeSize.isAccessibilitySize ? nil : 1)
            .minimumScaleFactor(0.72)
            .frame(minWidth: 64, maxWidth: .infinity, minHeight: 58)
            .foregroundStyle(.white)
            .padding(.horizontal, 8)
            .background(VisionGuidePalette.charcoal, in: RoundedRectangle(cornerRadius: 16))
    }

    private func performCameraAction() {
        guard scenePhase == .active, !camera.isStartingCamera, descriptionTask == nil else { return }
        cancelPendingInstructions()
        if camera.isCameraRunning {
            if camera.isPaused {
                camera.togglePause()
            }
            if camera.isModelLoading {
                firstDescriptionPending = true
                return
            }
            describeView()
        } else {
            firstDescriptionPending = true
            showCameraSettings = false
            lastDescription = nil
            automaticQuietUntil = 0
            speech.stop()
            camera.start()
            // Permission may already be denied and leave the same status on a second tap.
            if !camera.isStartingCamera { handleFirstDescription() }
        }
    }

    private func toggleHandsFree() {
        guard scenePhase == .active else { return }
        cancelPendingInstructions()
        if camera.handsFreeEnabled {
            camera.setHandsFreeEnabled(false)
            if autoStartDescriptionPending {
                firstDescriptionPending = false
                cancelDescription()
            }
            announce("Automatic descriptions are off.")
        } else {
            if camera.isCameraRunning && !camera.isModelLoading && !camera.modelAvailable {
                lastDescription = camera.modelMessage
                announce(camera.modelMessage)
                return
            }
            camera.setHandsFreeEnabled(true)
            if camera.isCameraRunning && !camera.isPaused && camera.modelAvailable {
                if descriptionTask == nil { announce("Automatic descriptions are on.") }
            } else {
                if !firstDescriptionPending && descriptionTask == nil {
                    autoStartDescriptionPending = true
                }
                performCameraAction()
            }
        }
    }

    private func speakAutomatically(_ message: String) -> Bool {
        guard !firstDescriptionPending, descriptionTask == nil,
              ProcessInfo.processInfo.systemUptime >= automaticQuietUntil,
              UIApplication.shared.applicationState == .active else {
            return false
        }
        if UIAccessibility.isVoiceOverRunning {
            var announcement = AttributedString(message)
            announcement.accessibilitySpeechAnnouncementPriority = .low
            AccessibilityNotification.Announcement(announcement).post()
            automaticQuietUntil = ProcessInfo.processInfo.systemUptime + 5
            return true
        }
        return speech.speak(message)
    }

    private func handleFirstDescription() {
        guard firstDescriptionPending, scenePhase == .active else { return }
        guard !camera.isStartingCamera, !camera.isModelLoading || cameraReady else { return }
        firstDescriptionPending = false
        if cameraReady {
            describeView()
        } else {
            autoStartDescriptionPending = false
            showCameraSettings = AVCaptureDevice.authorizationStatus(for: .video) == .denied
            let message = camera.isCameraRunning ? camera.modelMessage : camera.statusMessage
            lastDescription = message
            announce(message)
        }
    }

    private func describeView() {
        lastDescription = nil
        speech.stop()
        descriptionTask = Task { @MainActor in
            let description = await camera.describeCurrentView()
            guard !Task.isCancelled else { return }
            descriptionTask = nil
            autoStartDescriptionPending = false
            guard let description else { return }
            lastDescription = description
            announce(description)
        }
    }

    private func announce(_ message: String) {
        automaticQuietUntil = ProcessInfo.processInfo.systemUptime + 5
        if voiceOverEnabled {
            AccessibilityNotification.Announcement(message).post()
        } else {
            speech.speak(message, interrupt: true)
        }
    }

    private func cancelDescription() {
        descriptionTask?.cancel()
        descriptionTask = nil
        autoStartDescriptionPending = false
        lastDescription = nil
    }

    private func stopCamera() {
        firstDescriptionPending = false
        cancelDescription()
        camera.stop()
        speech.stop()
    }

    private func scheduleInstructions() {
        guard !voiceOverEnabled, !hasScheduledInstructions, scenePhase == .active,
              !camera.isCameraRunning, !camera.isStartingCamera else { return }
        hasScheduledInstructions = true
        instructionTask = Task { @MainActor in
            do {
                try await Task.sleep(nanoseconds: 700_000_000)
            } catch {
                return
            }
            guard !Task.isCancelled, scenePhase == .active else {
                hasScheduledInstructions = false
                instructionTask = nil
                return
            }
            speech.speakInstructions()
            instructionTask = nil
        }
    }

    private func cancelPendingInstructions() {
        guard instructionTask != nil else { return }
        instructionTask?.cancel()
        instructionTask = nil
    }
}
