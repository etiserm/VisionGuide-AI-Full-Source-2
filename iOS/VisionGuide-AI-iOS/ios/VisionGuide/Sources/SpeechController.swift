import AVFoundation
import Combine

enum PreferredSpeaker: String {
    case female
    case male

    var displayName: String {
        switch self {
        case .female: return "Female"
        case .male: return "Male"
        }
    }

    var systemGender: AVSpeechSynthesisVoiceGender {
        switch self {
        case .female: return .female
        case .male: return .male
        }
    }
}

@MainActor
final class SpeechController: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published private(set) var isEnabled = true
    @Published private(set) var volume: Float
    @Published private(set) var preferredSpeaker: PreferredSpeaker
    @Published private(set) var audioStatus = "Voice is ready."
    @Published private var installedVoices: [PreferredSpeaker: AVSpeechSynthesisVoice] = [:]

    private let synthesizer = AVSpeechSynthesizer()
    private let volumeKey = "speechVolume"
    private let speakerKey = "preferredSpeakerGender"
    private var activeUtteranceID: ObjectIdentifier?
    private var speechTimeout: Task<Void, Never>?
    private var sessionActive = false
    var isBusy: Bool { activeUtteranceID != nil || synthesizer.isSpeaking }
    private var statusAfterSpeech: String?
    private lazy var fallbackVoice = AVSpeechSynthesisVoice(language: "en-US")
        ?? AVSpeechSynthesisVoice(language: "en-GB")

    override init() {
        let savedVolume = UserDefaults.standard.object(forKey: volumeKey) as? Double
        volume = min(1.0, max(0.1, Float(savedVolume ?? 0.8)))
        let savedSpeaker = UserDefaults.standard.string(forKey: speakerKey)
        preferredSpeaker = PreferredSpeaker(rawValue: savedSpeaker ?? "") ?? .female
        super.init()
        synthesizer.delegate = self
        synthesizer.usesApplicationAudioSession = true
        refreshVoices()
    }

    func refreshVoices() {
        let voices = AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language == "en" || $0.language.hasPrefix("en-") }
        var choices: [PreferredSpeaker: AVSpeechSynthesisVoice] = [:]
        for speaker in [PreferredSpeaker.female, .male] {
            choices[speaker] = bestVoice(for: speaker, from: voices)
        }
        if installedVoices.mapValues(\.identifier) != choices.mapValues(\.identifier) {
            installedVoices = choices
        }
    }

    private func bestVoice(for speaker: PreferredSpeaker, from voices: [AVSpeechSynthesisVoice]) -> AVSpeechSynthesisVoice? {
        voices
            .filter { $0.gender == speaker.systemGender }
            .min {
                let firstRank = qualityRank($0.quality)
                let secondRank = qualityRank($1.quality)
                if firstRank != secondRank { return firstRank < secondRank }

                let firstIsUS = $0.language == "en-US"
                let secondIsUS = $1.language == "en-US"
                if firstIsUS != secondIsUS { return firstIsUS }

                let preferredName = speaker == .female ? "Ava" : "Evan"
                let firstPreferred = $0.name.localizedCaseInsensitiveContains(preferredName)
                let secondPreferred = $1.name.localizedCaseInsensitiveContains(preferredName)
                if firstPreferred != secondPreferred { return firstPreferred }

                return $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending
            }
    }

    private var selectedVoice: AVSpeechSynthesisVoice? {
        installedVoices[preferredSpeaker]
            ?? installedVoices[preferredSpeaker == .female ? .male : .female]
            ?? fallbackVoice
    }

    var voiceName: String {
        guard let voice = selectedVoice else { return "English voice" }
        return voice.name
    }

    var voiceQuality: String {
        guard let voice = selectedVoice else { return "English voice unavailable" }
        return "\(qualityName(voice.quality)) quality"
    }

    var voiceSetupHint: String? {
        guard installedVoices[.female]?.quality != .premium || installedVoices[.male]?.quality != .premium else {
            return nil
        }
        return "Download Enhanced or Premium English voices in iPhone Settings → Accessibility → Read & Speak → Voices."
    }

    @discardableResult
    func speak(_ text: String, interrupt: Bool = false, statusAfterSpeech: String? = nil) -> Bool {
        guard isEnabled, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            if !isEnabled { audioStatus = "Voice is muted." }
            return false
        }

        if interrupt {
            if isBusy { stop() }
        } else if isBusy {
            return false
        }

        guard let voice = selectedVoice else {
            audioStatus = "No English voice is available on this iPhone."
            return false
        }
        guard activateAudioSession() else { return false }

        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voice
        utterance.volume = volume
        utterance.rate = 0.48
        utterance.pitchMultiplier = 1.0
        utterance.preUtteranceDelay = 0.04
        utterance.postUtteranceDelay = 0.08
        audioStatus = "Starting voice…"
        let id = ObjectIdentifier(utterance)
        activeUtteranceID = id
        self.statusAfterSpeech = statusAfterSpeech
        synthesizer.speak(utterance)
        // Do not block later descriptions if the system drops a delegate callback.
        speechTimeout?.cancel()
        speechTimeout = Task { @MainActor [weak self] in
            do {
                try await Task.sleep(for: .seconds(12.0 + 0.15 * Double(text.count)))
            } catch { return }
            guard let self, self.activeUtteranceID == id else { return }
            self.stop()
            self.audioStatus = "Speech was interrupted. Try again."
        }
        return true
    }

    func speakInstructions() {
        speak(
            "Welcome to VisionGuide. Use Volume Up or Volume Down to adjust the voice. "
                + "Choose Female or Male to hear a sample. Activate the camera button to hear the first description. "
                + "Use the same button to describe again, or turn on automatic descriptions to hear changes. Use Stop Camera when you are done.",
            interrupt: true
        )
    }

    func adjustVolume(by change: Float, announce: Bool = true) {
        volume = min(1.0, max(0.1, volume + change))
        UserDefaults.standard.set(Double(volume), forKey: volumeKey)
        if announce { speak("Volume \(Int((volume * 100).rounded())) percent.", interrupt: true) }
    }

    func selectFemaleVoice() {
        selectVoice(.female)
    }

    func selectMaleVoice() {
        selectVoice(.male)
    }

    func toggle(announce: Bool = true) {
        isEnabled.toggle()
        if isEnabled && announce {
            speak("Voice is on.", interrupt: true)
        } else {
            stop()
        }
    }

    func stop() {
        speechTimeout?.cancel()
        speechTimeout = nil
        activeUtteranceID = nil
        statusAfterSpeech = nil
        synthesizer.stopSpeaking(at: .immediate)
        deactivateAudioSessionWhenIdle()
        audioStatus = isEnabled ? "Voice is ready." : "Voice is muted."
    }

    private func selectVoice(_ speaker: PreferredSpeaker) {
        guard let voice = installedVoices[speaker] else {
            let message = "No \(speaker.displayName.lowercased()) English voice is installed. Download one in iPhone Settings."
            if !speak(message, interrupt: true, statusAfterSpeech: message) {
                audioStatus = message
            }
            return
        }
        preferredSpeaker = speaker
        UserDefaults.standard.set(speaker.rawValue, forKey: speakerKey)

        speak(
            "Hello. I'm \(voice.name). I'll describe what I can see, clearly and calmly.",
            interrupt: true
        )
    }

    private func qualityRank(_ quality: AVSpeechSynthesisVoiceQuality) -> Int {
        if quality == .premium { return 0 }
        if quality == .enhanced { return 1 }
        return 2
    }

    private func qualityName(_ quality: AVSpeechSynthesisVoiceQuality) -> String {
        if quality == .premium { return "Premium" }
        if quality == .enhanced { return "Enhanced" }
        return "Standard"
    }

    private func activateAudioSession() -> Bool {
        let audioSession = AVAudioSession.sharedInstance()
        do {
            try audioSession.setCategory(
                .playback,
                mode: .spokenAudio,
                options: [.duckOthers]
            )
        } catch {
            do {
                try audioSession.setCategory(.playback, mode: .default)
            } catch {
                audioStatus = "Audio could not start: \(error.localizedDescription)"
                return false
            }
        }

        do {
            try audioSession.setActive(true)
            sessionActive = true
            return true
        } catch {
            audioStatus = "Audio could not start: \(error.localizedDescription)"
            return false
        }
    }

    private func deactivateAudioSessionWhenIdle() {
        guard sessionActive, !synthesizer.isSpeaking else { return }
        do {
            try AVAudioSession.sharedInstance().setActive(
                false,
                options: .notifyOthersOnDeactivation
            )
            sessionActive = false
        } catch {
            // Deactivation can fail during an iOS audio interruption; the next
            // utterance activates the session again before speaking.
        }
    }

    private func finishSpeech(_ utteranceID: ObjectIdentifier) {
        guard activeUtteranceID == utteranceID else {
            if activeUtteranceID == nil { deactivateAudioSessionWhenIdle() }
            return
        }
        speechTimeout?.cancel()
        speechTimeout = nil
        activeUtteranceID = nil
        deactivateAudioSessionWhenIdle()
        audioStatus = statusAfterSpeech ?? (isEnabled ? "Voice is ready." : "Voice is muted.")
        statusAfterSpeech = nil
    }

    nonisolated func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer,
        didStart utterance: AVSpeechUtterance
    ) {
        let voiceName = utterance.voice?.name ?? "English voice"
        let utteranceID = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in
            guard let self, activeUtteranceID == utteranceID else { return }
            audioStatus = "Speaking with \(voiceName)."
        }
    }

    nonisolated func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer,
        didFinish utterance: AVSpeechUtterance
    ) {
        let utteranceID = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in
            self?.finishSpeech(utteranceID)
        }
    }

    nonisolated func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer,
        didCancel utterance: AVSpeechUtterance
    ) {
        let utteranceID = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in
            self?.finishSpeech(utteranceID)
        }
    }
}
