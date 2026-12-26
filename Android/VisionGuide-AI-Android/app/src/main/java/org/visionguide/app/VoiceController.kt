package org.visionguide.app

import android.content.Context
import android.media.AudioAttributes
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.edit
import java.util.Locale
import kotlin.math.roundToInt

enum class Speaker(val key: String, val title: String) {
    FEMALE("female", "Female"),
    MALE("male", "Male")
}

class VoiceController(context: Context) {
    private val preferences = context.getSharedPreferences("visionguide", Context.MODE_PRIVATE)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var engineReady = false
    private var voiceAvailable = false
    private var initializationFailed = false
    private var pendingSpeech: String? = null
    private var speechTimeout: Runnable? = null
    private var userInteracted = false
    private var speakingId: String? = null
    private var speakingAutomaticDescription = false
    private var closed = false

    var status by mutableStateOf("Preparing voice…")
        private set
    var voiceChoiceNote by mutableStateOf("")
        private set
    var speaker by mutableStateOf(
        if (preferences.getString("speaker", Speaker.FEMALE.key) == Speaker.MALE.key) {
            Speaker.MALE
        } else Speaker.FEMALE
    )
        private set
    var volume by mutableFloatStateOf(preferences.getFloat("speechVolume", 0.8f).coerceIn(0.1f, 1f))
        private set
    var voiceName by mutableStateOf("System English voice")
        private set
    var isMuted by mutableStateOf(false)
        private set

    val volumePercent: Int get() = (volume * 100).roundToInt()

    private val engine = TextToSpeech(context.applicationContext) { result ->
        // Android can report startup failure before the constructor returns.
        mainHandler.post { initialize(result) }
    }

    private val startupTimeout = Runnable {
        if (!closed && !engineReady) {
            initializationFailed = true
            pendingSpeech = null
            status = "Voice startup timed out. Check Android text-to-speech settings."
        }
    }

    init {
        mainHandler.postDelayed(startupTimeout, 10_000L)
    }

    private fun initialize(result: Int) {
        mainHandler.removeCallbacks(startupTimeout)
        if (closed) return
        if (result != TextToSpeech.SUCCESS) {
            initializationFailed = true
            pendingSpeech = null
            status = "Speech engine could not start. Check Android text-to-speech settings."
            return
        }
        try {
            engine.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String) {
                    updateSpeechStatus(utteranceId, "Speaking…")
                }

                override fun onDone(utteranceId: String) {
                    updateSpeechStatus(utteranceId, "Voice is ready.", finished = true)
                }

                override fun onStop(utteranceId: String, interrupted: Boolean) {
                    updateSpeechStatus(utteranceId, "Voice is ready.", finished = true)
                }

                @Suppress("OVERRIDE_DEPRECATION")
                override fun onError(utteranceId: String) {
                    updateSpeechStatus(
                        utteranceId,
                        "Could not play speech. Check Android text-to-speech settings.",
                        finished = true
                    )
                }
            })
            // A slow engine can still become available after the startup timeout.
            initializationFailed = false
            engineReady = true
            chooseVoice(speaker)
        } catch (error: Exception) {
            engineReady = false
            initializationFailed = true
            pendingSpeech = null
            status = "Speech setup failed: ${error.message ?: "check the text-to-speech engine"}"
            return
        }
        val text = pendingSpeech
        pendingSpeech = null
        status = idleStatus()
        if (text != null) speak(text)
    }

    fun refreshVoiceIfNeeded() {
        if (!closed && engineReady && !voiceAvailable) {
            chooseVoice(speaker)
            status = idleStatus()
        }
    }

    private fun clearTimeout() {
        speechTimeout?.let { mainHandler.removeCallbacks(it) }
        speechTimeout = null
    }

    private fun updateSpeechStatus(utteranceId: String, message: String, finished: Boolean = false) {
        mainHandler.post {
            if (!closed && speakingId == utteranceId) {
                if (finished) {
                    clearTimeout()
                    speakingId = null
                    speakingAutomaticDescription = false
                }
                status = message
            }
        }
    }

    fun speakGuideOnLaunch(text: String) {
        if (!userInteracted && !isSpeaking) speak(text)
    }

    fun speak(text: String): Boolean {
        userInteracted = true
        if (closed || isMuted || text.isBlank()) return false
        if (initializationFailed || (engineReady && !voiceAvailable)) {
            status = "Speech is unavailable. Check Android text-to-speech settings."
            return false
        }
        if (!engineReady) {
            pendingSpeech = text
            status = "Voice is loading…"
            return true
        }
        speakingAutomaticDescription = false
        val parameters = android.os.Bundle().apply {
            putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, volume)
            putFloat(TextToSpeech.Engine.KEY_PARAM_PAN, 0f)
        }
        val utteranceId = "visionguide-${System.nanoTime()}"
        speakingId = utteranceId
        status = "Preparing speech…"
        clearTimeout()
        val result = runCatching {
            engine.speak(text, TextToSpeech.QUEUE_FLUSH, parameters, utteranceId)
        }.getOrDefault(TextToSpeech.ERROR)
        if (result != TextToSpeech.SUCCESS) {
            speakingId = null
            status = "Speech failed. Check the installed text-to-speech engine and voice data."
            return false
        }
        // Some engines stop delivering callbacks after an audio interruption.
        // Never let an abandoned utterance block every later automatic description.
        val timeout = Runnable {
            if (!closed && speakingId == utteranceId) {
                stop()
                status = "Speech was interrupted. Try again."
            }
        }
        speechTimeout = timeout
        mainHandler.postDelayed(timeout, 12_000L + text.length * 150L)
        return true
    }

    fun speakWhenIdle(text: String): Boolean = !isSpeaking && speak(text)

    val isSpeaking: Boolean
        get() = speakingId != null || pendingSpeech != null

    fun speakAutomaticDescription(text: String): Boolean {
        if (!voiceAvailable || isSpeaking || !speak(text)) return false
        speakingAutomaticDescription = true
        return true
    }

    val isPreparing: Boolean get() = !engineReady && !initializationFailed && !closed

    fun stopAutomaticDescription() {
        if (speakingAutomaticDescription && isSpeaking) stop()
    }

    fun adjustVolume(amount: Float, announce: Boolean) {
        volume = ((volume + amount) * 10).roundToInt().coerceIn(1, 10) / 10f
        preferences.edit { putFloat("speechVolume", volume) }
        if (announce) speak("Volume $volumePercent percent.")
    }

    fun selectSpeaker(selection: Speaker, announce: Boolean) {
        speaker = selection
        preferences.edit { putString("speaker", selection.key) }
        val matchedPreference = chooseVoice(selection)
        if (!announce && engineReady) status = idleStatus()
        if (announce) {
            speak(
                if (matchedPreference) "Hello. This is your ${selection.title.lowercase()} voice."
                else "Hello. This is the available English voice."
            )
        }
    }

    fun toggleMute(announce: Boolean) {
        isMuted = !isMuted
        if (isMuted) {
            stop()
        } else if (announce) {
            speak("Voice is on.")
        } else {
            status = idleStatus()
        }
    }

    private fun chooseVoice(selection: Speaker): Boolean {
        if (!engineReady) return false
        try {
            // Include the current offline voice for engines with an empty catalogue.
            val installed = runCatching { engine.voices.orEmpty() }.getOrDefault(emptySet())
            val fallback = listOfNotNull(runCatching { engine.voice }.getOrNull(), runCatching { engine.defaultVoice }.getOrNull())
            val englishVoices = (installed + fallback)
                .distinctBy { it.name }
                .filter {
                    it.locale.language == "en" && !it.isNetworkConnectionRequired &&
                        TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features.orEmpty()
                }

            val genderTokens = if (selection == Speaker.FEMALE) {
                listOf("female", "woman", "samantha", "ava", "zira", "susan")
            } else {
                listOf("male", "man", "daniel", "alex", "david", "mark")
            }
            val selected = englishVoices
                .sortedWith(
                    compareByDescending<Voice> { voiceMatchesHint(it, genderTokens) }
                        .thenByDescending { it.quality }
                        .thenByDescending { it.locale.country == "US" }
                        .thenBy { it.latency }
                        .thenBy { it.name }
                )
                .firstOrNull { runCatching { engine.setVoice(it) == TextToSpeech.SUCCESS }.getOrDefault(false) }

            if (selected != null) {
                voiceAvailable = true
                voiceName = selected.name
                val matched = voiceMatchesHint(selected, genderTokens)
                voiceChoiceNote = if (matched) "" else "Using an installed English voice. Both options may sound the same."
                return matched
            }
        } catch (error: Exception) {
            voiceChoiceNote = "Could not select a voice: ${error.message ?: "check text-to-speech settings"}"
            voiceAvailable = false
            voiceName = "English voice unavailable"
            return false
        }
        voiceAvailable = false
        voiceName = "English voice unavailable"
        voiceChoiceNote = "Download an offline English voice in Android text-to-speech settings."
        return false
    }

    private fun voiceMatchesHint(voice: Voice, hints: List<String>): Boolean {
        val tokens = Regex("[a-z0-9]+")
            .findAll("${voice.name} ${voice.locale}".lowercase(Locale.ROOT))
            .map { it.value }
            .toSet()
        return hints.any(tokens::contains)
    }

    fun close() {
        if (closed) return
        mainHandler.removeCallbacks(startupTimeout)
        stop()
        closed = true
        runCatching { engine.shutdown() }
    }

    fun stop() {
        if (closed) return
        userInteracted = true
        clearTimeout()
        pendingSpeech = null
        speakingId = null
        speakingAutomaticDescription = false
        if (engineReady) runCatching { engine.stop() }
        status = idleStatus()
    }

    private fun idleStatus(): String = when {
        isMuted -> "Voice is muted."
        voiceAvailable -> "Voice is ready."
        initializationFailed || engineReady -> "Speech is unavailable. Check Android text-to-speech settings."
        else -> "Preparing voice…"
    }
}
