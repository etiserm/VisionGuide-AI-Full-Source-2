import AVFoundation
import Combine
import CoreMedia
import CoreVideo

final class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published private(set) var statusMessage = "Camera is not running."
    @Published private(set) var isCameraRunning = false
    @Published private(set) var isStartingCamera = false
    @Published private(set) var isPaused = false
    @Published private(set) var modelAvailable = false
    @Published private(set) var isModelLoading = false
    @Published private(set) var modelMessage = "Recognition model loads when the camera starts."
    @Published private(set) var handsFreeEnabled = false
    @Published var sensitivity: Double {
        didSet { UserDefaults.standard.set(sensitivity, forKey: "confidenceThreshold") }
    }

    @Published var automaticAnnouncementsEnabled: Bool {
        didSet {
            UserDefaults.standard.set(automaticAnnouncementsEnabled, forKey: "automaticAnnouncementsEnabled")
            objectTracks.removeAll()
            updateAnalysisOptions()
        }
    }

    @Published var uncertaintyAlertsEnabled: Bool {
        didSet {
            UserDefaults.standard.set(uncertaintyAlertsEnabled, forKey: "uncertaintyAlertsEnabled")
            uncertainTracks.removeAll()
            updateAnalysisOptions()
        }
    }

    @Published var distanceEstimatesEnabled: Bool {
        didSet {
            UserDefaults.standard.set(distanceEstimatesEnabled, forKey: "distanceEstimatesEnabled")
            updateAnalysisOptions()
        }
    }

    let session = AVCaptureSession()
    var onEvent: ((String) -> Bool)?
    var onFailure: ((String) -> Void)?
    var onHandsFreeDescription: ((String) -> Bool)?

    private let sessionQueue = DispatchQueue(label: "visionguide.camera.session")
    private let inferenceQueue = DispatchQueue(label: "visionguide.camera.inference", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let stateLock = NSLock()
    private var frameProcessor: FrameProcessor?
    private var isConfigured = false
    private var sessionObservers: [NSObjectProtocol] = []
    private var pausedStorage = false
    private var analysisEnabledStorage = false
    private var modelGeneration = 0
    private var analysisGeneration = 0
    private var earliestFrameTime: TimeInterval = .infinity
    private var continuousAnalysis = false
    private var estimateDistance = false
    private var requestedFrameTime: TimeInterval?
    // Accessed only on inferenceQueue.
    private var lastInferenceTime: TimeInterval = 0
    private var lastAttemptedRequest: TimeInterval?
    private var lastCompletedRequest: TimeInterval?
    private let inferenceInterval: TimeInterval = 0.25
    private let maximumResultAge: TimeInterval = 1.5
    private var horizontalFieldOfViewDegrees: CGFloat?
    private var lastAnalyzedFrameTime: TimeInterval?
    private struct DescriptionRequest {
        let id: UUID
        let requestedAt: TimeInterval
        let result: CheckedContinuation<String?, Never>
    }
    private var descriptionRequest: DescriptionRequest?
    private var descriptionDeadline: Task<Void, Never>?
    private var didAnalysisFail = false
    private var consecutiveFailures = 0
    private var awaitingFirstInference = true

    private struct TrackState {
        var consecutiveFrames = 0
        var lastSeenFrame = 0
        var announced = false
    }

    private var frameNumber = 0
    private var objectTracks: [String: TrackState] = [:]
    private var uncertainTracks: [String: TrackState] = [:]
    private var lastAutomaticSpeechTime: TimeInterval = 0
    private var lastUncertaintySpeechTime: TimeInterval = 0
    private var handsFreeCandidate: [String] = []
    private var handsFreeCandidateFrames = 0
    private var handsFreeCandidateSince: TimeInterval = 0
    private var lastDescribedScene: [String] = []
    private var lastHandsFreeDescription: TimeInterval?

    private let urgentLabels: Set<String> = [
        "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
        "stairs", "staircase", "pothole", "curb", "kerb",
        "construction barrier", "barrier", "traffic cone", "bollard",
        "pole", "manhole cover", "person", "pedestrian", "wheelchair", "dog",
    ]

    private var wantsCameraRunning: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return analysisEnabledStorage
    }

    private var currentModelGeneration: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return modelGeneration
    }

    private var currentAnalysisGeneration: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return analysisGeneration
    }

    private static var hostTime: TimeInterval {
        CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
    }

    override init() {
        sensitivity = UserDefaults.standard.object(forKey: "confidenceThreshold") as? Double ?? 0.25
        automaticAnnouncementsEnabled = UserDefaults.standard.bool(forKey: "automaticAnnouncementsEnabled")
        uncertaintyAlertsEnabled = UserDefaults.standard.bool(forKey: "uncertaintyAlertsEnabled")
        distanceEstimatesEnabled = UserDefaults.standard.bool(forKey: "distanceEstimatesEnabled")
        super.init()
        updateAnalysisOptions()
    }

    deinit {
        for observer in sessionObservers { NotificationCenter.default.removeObserver(observer) }
    }

    func start() {
        guard !isCameraRunning, !isStartingCamera else { return }
        awaitingFirstInference = true
        consecutiveFailures = 0
        resetAnalysisHistory()
        stateLock.lock()
        analysisEnabledStorage = true
        analysisGeneration += 1
        earliestFrameTime = .infinity
        let generation = modelGeneration
        stateLock.unlock()
        isStartingCamera = true
        statusMessage = "Starting camera…"

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            configureAndStartSession(generation: generation)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                DispatchQueue.main.async {
                    guard self.wantsCameraRunning,
                          self.currentModelGeneration == generation
                    else { return }
                    if granted {
                        self.configureAndStartSession(generation: generation)
                    } else {
                        self.failToStart("Camera access was not allowed.")
                    }
                }
            }
        case .denied, .restricted:
            failToStart("Allow camera access in iPhone Settings to start.")
        @unknown default:
            failToStart("Camera permission status is unavailable.")
        }
    }

    func stop() {
        setHandsFreeEnabled(false)
        isStartingCamera = false
        isCameraRunning = false
        isPaused = false
        stateLock.lock()
        pausedStorage = false
        analysisEnabledStorage = false
        modelGeneration += 1
        analysisGeneration += 1
        earliestFrameTime = .infinity
        stateLock.unlock()
        statusMessage = "Camera is not running."
        finishDescription(with: nil)
        resetAnalysisHistory()
        objectTracks.removeAll(keepingCapacity: false)
        uncertainTracks.removeAll(keepingCapacity: false)
        modelAvailable = false
        isModelLoading = false
        modelMessage = "Recognition model loads when the camera starts."

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            self.frameProcessor = nil
        }

        sessionQueue.async { [weak self] in
            guard let self else { return }
            for observer in self.sessionObservers { NotificationCenter.default.removeObserver(observer) }
            self.sessionObservers.removeAll()
            if self.session.isRunning || self.session.isInterrupted {
                self.session.stopRunning()
            }
        }
    }

    // Install and remove observers on sessionQueue. A late notification from a
    // stopped session must not close a new session using the same camera.
    private func observeSession(generation: Int) {
        let failures: [(Notification.Name, String)] = [
            (AVCaptureSession.runtimeErrorNotification, "The camera stopped unexpectedly. Tap Camera to try again."),
            (AVCaptureSession.wasInterruptedNotification, "The camera was interrupted. Tap Camera to try again."),
        ]
        for (name, message) in failures {
            let token = NotificationCenter.default.addObserver(
                forName: name, object: session, queue: nil
            ) { [weak self] _ in
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.currentModelGeneration == generation else { return }
                    self.stopAfterFailure(message)
                }
            }
            sessionObservers.append(token)
        }
    }

    private func stopAfterFailure(_ message: String) {
        stop()
        statusMessage = message
        onFailure?(message)
    }

    private func failToStart(_ message: String) {
        stop()
        statusMessage = message
    }

    func togglePause() {
        guard isCameraRunning else { return }
        stateLock.lock()
        pausedStorage.toggle()
        let paused = pausedStorage
        analysisGeneration += 1
        earliestFrameTime = paused ? .infinity : Self.hostTime
        stateLock.unlock()

        finishDescription(with: nil)
        resetAnalysisHistory()
        if paused { setHandsFreeEnabled(false) }
        isPaused = paused
        statusMessage = paused ? "Live analysis is paused." : cameraRunningStatus
    }

    @MainActor
    func describeCurrentView() async -> String? {
        guard !Task.isCancelled else { return nil }
        if isPaused {
            return "Camera analysis is paused. Resume it to describe the current view."
        }
        guard isCameraRunning else { return nil }
        guard modelAvailable else {
            return isModelLoading
                ? "Object recognition is loading. Please try again in a moment."
                : "Object recognition is currently unavailable."
        }

        let id = UUID()
        return await withTaskCancellationHandler {
            await withCheckedContinuation { result in
                guard !Task.isCancelled else {
                    result.resume(returning: nil)
                    return
                }
                finishDescription(with: nil)
                didAnalysisFail = false
                let requestedAt = Self.hostTime
                descriptionRequest = DescriptionRequest(id: id, requestedAt: requestedAt, result: result)
                stateLock.lock()
                requestedFrameTime = requestedAt
                stateLock.unlock()
                // Core ML can compile its first prediction lazily. Allow time for
                // warm-up, but always require a fresh frame, even on first launch.
                let timeout: TimeInterval = awaitingFirstInference ? 8 : maximumResultAge
                descriptionDeadline = Task { @MainActor [weak self] in
                    guard let self else { return }
                    do {
                        try await Task.sleep(for: .seconds(timeout))
                    } catch {
                        return
                    }
                    guard self.descriptionRequest?.id == id else { return }
                    self.finishDescription(with: self.didAnalysisFail
                        ? "I couldn't analyze a recent camera frame. Please try again."
                        : "I haven't analyzed a fresh camera frame yet. Please try again.")
                }
            }
        } onCancel: { [weak self] in
            Task { @MainActor in
                guard self?.descriptionRequest?.id == id else { return }
                self?.finishDescription(with: nil)
            }
        }
    }

    private func finishDescription(with message: String?) {
        guard let request = descriptionRequest else { return }
        descriptionRequest = nil
        descriptionDeadline?.cancel()
        descriptionDeadline = nil
        stateLock.lock()
        requestedFrameTime = nil
        stateLock.unlock()
        request.result.resume(returning: message)
    }

    private func updateAnalysisOptions() {
        stateLock.lock()
        continuousAnalysis = handsFreeEnabled || automaticAnnouncementsEnabled || uncertaintyAlertsEnabled
        estimateDistance = distanceEstimatesEnabled
        stateLock.unlock()
    }

    func setHandsFreeEnabled(_ enabled: Bool) {
        guard handsFreeEnabled != enabled else { return }
        handsFreeEnabled = enabled
        updateAnalysisOptions()
        handsFreeCandidate.removeAll()
        handsFreeCandidateFrames = 0
        lastDescribedScene.removeAll()
        lastHandsFreeDescription = nil
        objectTracks.removeAll()
        uncertainTracks.removeAll()
    }

    private func configureAndStartSession(generation: Int) {
        loadModelIfNeeded(generation: generation)
        sessionQueue.async { [weak self] in
            guard let self else { return }
            guard self.wantsCameraRunning,
                  self.currentModelGeneration == generation
            else { return }
            guard !self.isConfigured else {
                self.startConfiguredSession(generation: generation)
                return
            }

            self.session.beginConfiguration()
            if self.session.canSetSessionPreset(.vga640x480) {
                self.session.sessionPreset = .vga640x480
            }
            var cameraInput: AVCaptureDeviceInput?

            do {
                guard let camera = AVCaptureDevice.default(
                    .builtInWideAngleCamera,
                    for: .video,
                    position: .back
                ) else {
                    throw CameraError.backCameraUnavailable
                }

                let input = try AVCaptureDeviceInput(device: camera)
                cameraInput = input
                guard self.session.canAddInput(input) else {
                    throw CameraError.cannotAddCameraInput
                }
                self.session.addInput(input)

                self.videoOutput.alwaysDiscardsLateVideoFrames = true
                self.videoOutput.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String:
                        kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                ]
                self.videoOutput.setSampleBufferDelegate(
                    self,
                    queue: self.inferenceQueue
                )

                guard self.session.canAddOutput(self.videoOutput) else {
                    throw CameraError.cannotAddVideoOutput
                }
                self.session.addOutput(self.videoOutput)

                self.session.commitConfiguration()
                self.isConfigured = true
                // The session may select a cropped VGA format when configuration is committed.
                let fieldOfView = CGFloat(camera.activeFormat.videoFieldOfView)
                self.stateLock.lock()
                self.horizontalFieldOfViewDegrees = fieldOfView > 0 ? fieldOfView : nil
                self.stateLock.unlock()
                self.startConfiguredSession(generation: generation)
            } catch {
                if let cameraInput,
                   self.session.inputs.contains(where: { $0 === cameraInput }) {
                    self.session.removeInput(cameraInput)
                }
                if self.session.outputs.contains(where: { $0 === self.videoOutput }) {
                    self.session.removeOutput(self.videoOutput)
                }
                self.videoOutput.setSampleBufferDelegate(nil, queue: nil)
                self.isConfigured = false
                self.session.commitConfiguration()
                DispatchQueue.main.async {
                    guard self.currentModelGeneration == generation else { return }
                    self.failToStart(error.localizedDescription)
                }
            }
        }
    }

    // Called on sessionQueue. Opening the capture gate here excludes frames from a previous run.
    private func startConfiguredSession(generation: Int) {
        guard wantsCameraRunning, currentModelGeneration == generation else { return }
        observeSession(generation: generation)
        if !session.isRunning { session.startRunning() }

        let started = session.isRunning && !session.isInterrupted
        stateLock.lock()
        let requestIsCurrent = analysisEnabledStorage && modelGeneration == generation
        if started && requestIsCurrent {
            earliestFrameTime = Self.hostTime
        }
        stateLock.unlock()

        guard requestIsCurrent else {
            if started { session.stopRunning() }
            return
        }

        DispatchQueue.main.async {
            guard self.currentModelGeneration == generation else { return }
            guard started else {
                self.failToStart("The camera could not start. Tap to try again.")
                return
            }
            self.isStartingCamera = false
            self.statusMessage = self.cameraRunningStatus
            self.isCameraRunning = true
        }
    }

    private var cameraRunningStatus: String {
        if isPaused { return "Live analysis is paused." }
        if modelAvailable {
            return "Camera is running."
        }
        return isModelLoading
            ? "Camera is running; object recognition is loading."
            : "Camera is running; object recognition is unavailable."
    }

    private func loadModelIfNeeded(generation: Int) {
        guard !modelAvailable, !isModelLoading else { return }
        isModelLoading = true
        modelMessage = "Loading object recognition…"

        inferenceQueue.async { [weak self] in
            guard let self, self.currentModelGeneration == generation else { return }

            do {
                self.frameProcessor = try FrameProcessor()
                DispatchQueue.main.async {
                    guard self.wantsCameraRunning,
                          self.currentModelGeneration == generation
                    else { return }
                    self.modelAvailable = true
                    self.isModelLoading = false
                    self.modelMessage = "Object model loaded."
                    if self.isCameraRunning {
                        self.statusMessage = self.cameraRunningStatus
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    guard self.wantsCameraRunning,
                          self.currentModelGeneration == generation
                    else { return }
                    self.stopAfterFailure(error.localizedDescription)
                }
            }
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        stateLock.lock()
        let isPausedNow = pausedStorage
        let analysisEnabledNow = analysisEnabledStorage
        let fieldOfView = horizontalFieldOfViewDegrees
        let generation = analysisGeneration
        let earliestFrame = earliestFrameTime
        let continuous = continuousAnalysis
        let requestedAt = requestedFrameTime
        let shouldEstimateDistance = estimateDistance
        stateLock.unlock()

        guard analysisEnabledNow,
              !isPausedNow,
              continuous || (requestedAt != nil && requestedAt != lastCompletedRequest),
              let processor = frameProcessor,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer)
        else {
            return
        }

        let now = Self.hostTime
        let shouldPrioritize = requestedAt != nil && requestedAt != lastAttemptedRequest
        guard (shouldPrioritize || now - lastInferenceTime >= inferenceInterval),
              let clock = session.synchronizationClock
        else { return }
        // Frame timestamps use the capture session's clock. Convert them to the host
        // clock used by requests so a queued pre-tap or pre-resume frame can't qualify.
        let frameTime = CMTimeGetSeconds(CMSyncConvertTime(
            CMSampleBufferGetPresentationTimeStamp(sampleBuffer),
            from: clock,
            to: CMClockGetHostTimeClock()
        ))
        guard frameTime.isFinite,
              frameTime >= earliestFrame,
              continuous || requestedAt.map({ frameTime >= $0 }) == true,
              frameTime <= now,
              now - frameTime < maximumResultAge
        else { return }
        lastInferenceTime = now
        let servesRequest = requestedAt.map { frameTime >= $0 } ?? false
        if servesRequest { lastAttemptedRequest = requestedAt }

        do {
            let detections = try autoreleasepool {
                let results = try processor.process(
                    pixelBuffer,
                    horizontalFieldOfViewDegrees: shouldEstimateDistance && (servesRequest || continuous) ? fieldOfView : nil
                )
                return RecognitionFilter.resolve(results)
            }
            guard Self.hostTime - frameTime < maximumResultAge else { return }
            if servesRequest { lastCompletedRequest = requestedAt }
            DispatchQueue.main.async { [weak self] in
                guard let self,
                      self.isCameraRunning,
                      self.currentAnalysisGeneration == generation
                else { return }
                self.handle(detections, capturedAt: frameTime)
            }
        } catch {
            DispatchQueue.main.async { [weak self] in
                guard let self,
                      self.isCameraRunning,
                      self.currentAnalysisGeneration == generation
                else { return }
                self.resetAnalysisHistory()
                self.didAnalysisFail = true
                self.consecutiveFailures += 1
                if self.consecutiveFailures >= 3 {
                    self.stopAfterFailure("Object recognition stopped after repeated errors. Tap Camera to try again.")
                    return
                }
                let message = "Frame analysis failed: \(error.localizedDescription)"
                if self.statusMessage != message { self.statusMessage = message }
            }
        }
    }

    private func resetAnalysisHistory() {
        lastAnalyzedFrameTime = nil
        handsFreeCandidateFrames = 0
        didAnalysisFail = false
        // A missing frame breaks the consecutive-frame requirement. Keep existing
        // announced flags through a brief pause or error to avoid repeating speech.
        frameNumber += 1
    }

    private func handle(_ detections: [ObjectDetection], capturedAt frameTime: TimeInterval) {
        let now = Self.hostTime
        guard now - frameTime < maximumResultAge else {
            // The main queue may have received this result too late. Permit a retry.
            if let requestedAt = descriptionRequest?.requestedAt, frameTime >= requestedAt {
                inferenceQueue.async { [weak self] in
                    if self?.lastCompletedRequest == requestedAt { self?.lastCompletedRequest = nil }
                }
            }
            return
        }
        if let lastAnalyzedFrameTime, frameTime - lastAnalyzedFrameTime >= maximumResultAge {
            resetAnalysisHistory()
        }
        lastAnalyzedFrameTime = frameTime
        awaitingFirstInference = false
        consecutiveFailures = 0
        frameNumber += 1
        let accepted = detections.filter { Double($0.confidence) >= sensitivity }
        didAnalysisFail = false
        let currentStatus = cameraRunningStatus
        if statusMessage != currentStatus { statusMessage = currentStatus }

        if let requestedAt = descriptionRequest?.requestedAt, frameTime >= requestedAt {
            if handsFreeEnabled {
                handsFreeCandidateFrames = 0
                lastDescribedScene = SceneDescription.dominantObjects(from: accepted).map(\.id).sorted()
                lastHandsFreeDescription = now
            }
            finishDescription(with: SceneDescription.make(from: accepted, includeDistance: distanceEstimatesEnabled))
            return
        }

        if handsFreeEnabled {
            updateHandsFreeDescription(detections: accepted, capturedAt: frameTime)
            return
        }

        if automaticAnnouncementsEnabled {
            updateAutomaticAnnouncements(detections: accepted.sorted { $0.priorityScore < $1.priorityScore }, now: now)
        }
        if uncertaintyAlertsEnabled {
            updateUncertaintyAlerts(detections: detections, accepted: accepted, now: now)
        }
    }

    private func updateHandsFreeDescription(detections: [ObjectDetection], capturedAt frameTime: TimeInterval) {
        let objects = SceneDescription.dominantObjects(from: detections)
        let scene = objects.map(\.id).sorted()
        if handsFreeCandidateFrames == 0 || scene != handsFreeCandidate {
            handsFreeCandidate = scene
            handsFreeCandidateFrames = 1
            handsFreeCandidateSince = frameTime
            return
        }
        handsFreeCandidateFrames = min(handsFreeCandidateFrames + 1, 3)
        guard handsFreeCandidateFrames >= 3, frameTime - handsFreeCandidateSince >= 0.6 else { return }
        if scene.isEmpty {
            lastDescribedScene.removeAll()
            return
        }
        let now = Self.hostTime
        guard scene != lastDescribedScene,
              lastHandsFreeDescription.map({ now - $0 >= 8 }) ?? true,
              onHandsFreeDescription?(SceneDescription.make(from: objects)) == true else { return }
        lastDescribedScene = scene
        lastHandsFreeDescription = now
    }

    private func updateAutomaticAnnouncements(detections: [ObjectDetection], now: TimeInterval) {
        var newEventDetections: [ObjectDetection] = []
        var seenObjectKeys = Set<String>()

        for detection in detections where urgentLabels.contains(detection.label) && detection.confidence >= 0.45 {
            let key = trackKey(for: detection)
            guard seenObjectKeys.insert(key).inserted else { continue }
            var state = objectTracks[key] ?? TrackState()
            state.consecutiveFrames = state.lastSeenFrame == frameNumber - 1
                ? state.consecutiveFrames + 1
                : 1
            state.lastSeenFrame = frameNumber

            if state.consecutiveFrames >= 3, !state.announced {
                newEventDetections.append(detection)
            }
            objectTracks[key] = state
        }

        removeStaleTracks(from: &objectTracks)

        if now - lastAutomaticSpeechTime >= 2.5,
           let mostImportant = newEventDetections.min(by: {
               $0.priorityScore < $1.priorityScore
           }) {
            let singleObject = detections.lazy.filter { $0.id == mostImportant.id }.prefix(2).count == 1
            let message = automaticMessage(for: mostImportant, singleObject: singleObject)
            if onEvent?(message) == true {
                lastAutomaticSpeechTime = now
                let key = trackKey(for: mostImportant)
                if var state = objectTracks[key] {
                    state.announced = true
                    objectTracks[key] = state
                }
            }
        }
    }

    private func updateUncertaintyAlerts(
        detections: [ObjectDetection],
        accepted: [ObjectDetection],
        now: TimeInterval
    ) {
        removeStaleTracks(from: &uncertainTracks)

        let confirmedObjectNearCenter = accepted.contains {
            urgentLabels.contains($0.label) && $0.confidence >= 0.45 && isInForwardZone($0)
        }
        guard !confirmedObjectNearCenter else { return }

        var stableCandidates: [ObjectDetection] = []
        var seenUncertainKeys = Set<String>()

        for detection in detections where
            urgentLabels.contains(detection.label)
                && Double(detection.confidence) >= 0.18
                && Double(detection.confidence) < min(sensitivity, 0.30)
                && detection.areaRatio >= 0.004
                && isInForwardZone(detection) {
            let key = trackKey(for: detection)
            guard seenUncertainKeys.insert(key).inserted else { continue }
            var state = uncertainTracks[key] ?? TrackState()
            state.consecutiveFrames = state.lastSeenFrame == frameNumber - 1
                ? state.consecutiveFrames + 1
                : 1
            state.lastSeenFrame = frameNumber

            if state.consecutiveFrames >= 18 && !state.announced {
                stableCandidates.append(detection)
            }
            uncertainTracks[key] = state
        }

        removeStaleTracks(from: &uncertainTracks)

        guard now - lastUncertaintySpeechTime >= 25,
              let candidate = stableCandidates.min(by: {
                  $0.priorityScore < $1.priorityScore
              })
        else {
            return
        }

        let candidateKey = trackKey(for: candidate)
        let message = "There may be an object near the center of the camera view."
        if onEvent?(message) == true {
            if var state = uncertainTracks[candidateKey] {
                state.announced = true
                uncertainTracks[candidateKey] = state
            }
            lastUncertaintySpeechTime = now
        }
    }

    private func removeStaleTracks(from tracks: inout [String: TrackState]) {
        tracks = tracks.filter { frameNumber - $0.value.lastSeenFrame <= 10 }
    }

    private func trackKey(for detection: ObjectDetection) -> String {
        "\(detection.label)|\(detection.zone)"
    }

    private func isInForwardZone(_ detection: ObjectDetection) -> Bool {
        (0.25...0.75).contains(detection.centerX)
            && detection.bottomRatio <= 0.32
    }

    private func automaticMessage(for detection: ObjectDetection, singleObject: Bool) -> String {
        let label: String
        if detection.label == "person" {
            label = "A person"
        } else if detection.label == "stairs" {
            label = "Stairs"
        } else {
            let article = "aeiou".contains(detection.label.first ?? "z") ? "An" : "A"
            label = "\(article) \(detection.label)"
        }

        let verb = detection.label == "stairs" ? "have appeared" : "has appeared"
        let position = SceneDescription.positionPhrase(for: detection.zone)
        let distance = distanceEstimatesEnabled && singleObject ? SceneDescription.distancePhrase(for: detection.distanceSteps) : ""
        return "\(label) \(verb) \(position)\(distance)."
    }
}

private enum CameraError: LocalizedError {
    case backCameraUnavailable
    case cannotAddCameraInput
    case cannotAddVideoOutput

    var errorDescription: String? {
        switch self {
        case .backCameraUnavailable:
            return "The iPhone back camera is unavailable."
        case .cannotAddCameraInput:
            return "The camera input could not be started."
        case .cannotAddVideoOutput:
            return "The camera video stream could not be started."
        }
    }
}
