package org.visionguide.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.Settings
import android.view.View
import android.view.accessibility.AccessibilityManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.hideFromAccessibility
import androidx.compose.ui.semantics.isTraversalGroup
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.traversalIndex
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.camera.view.PreviewView
import kotlinx.coroutines.delay
import java.util.concurrent.atomic.AtomicReference

private val Beige = Color(0xFFF5F0E6)
private val Sand = Color(0xFFE5DED1)
private val Charcoal = Color(0xFF383A3D)
private val Ink = Color(0xFF2E3033)
private const val STARTUP_WAIT_MS = 15_000L
private const val MANUAL_DESCRIPTION_QUIET_MS = 5_000L
private const val GuideInstructions =
    "Select Describe view to hear about objects. You can also tap the camera panel. " +
        "Select Start auto describe to hear updates when the scene changes. Use Stop camera when you're done."

class MainActivity : ComponentActivity() {
    private lateinit var voice: VoiceController

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        voice = VoiceController(this)
        setContent { VisionGuideApp(voice) }
    }

    override fun onResume() {
        super.onResume()
        if (::voice.isInitialized) voice.refreshVoiceIfNeeded()
    }

    override fun onDestroy() {
        voice.close()
        super.onDestroy()
    }
}

@Composable
private fun VisionGuideApp(voice: VoiceController) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraRunner = remember(context) { CameraRunner(context) }
    val automaticSceneDescription = remember { AutomaticSceneDescription() }
    val preferences = remember(context) { context.getSharedPreferences("visionguide", 0) }
    val accessibility = remember(context) { context.getSystemService(AccessibilityManager::class.java) }
    var touchExploration by remember(accessibility) { mutableStateOf(accessibility?.isTouchExplorationEnabled == true) }

    var cameraActive by remember { mutableStateOf(false) }
    var cameraPaused by remember { mutableStateOf(false) }
    var cameraStatus by remember { mutableStateOf("Camera is off.") }
    var cameraReady by remember { mutableStateOf(false) }
    var cameraPermissionDenied by remember { mutableStateOf(false) }
    var sensitivity by remember { mutableFloatStateOf(preferences.getFloat("sensitivity", 0.25f).coerceIn(0.2f, 0.5f)) }
    var automaticAlerts by remember { mutableStateOf(preferences.getBoolean("automaticAlerts", false)) }
    var stepEstimates by remember { mutableStateOf(preferences.getBoolean("stepEstimates", false)) }
    var settingsExpanded by remember { mutableStateOf(false) }
    var descriptionRequestedAt by remember { mutableStateOf<Long?>(null) }
    var lastDescription by remember { mutableStateOf<String?>(null) }
    var descriptionFeedback by remember { mutableStateOf<String?>(null) }
    var repeatRequestedAt by remember { mutableStateOf<Long?>(null) }
    var autoDescribeStartedAt by remember { mutableStateOf<Long?>(null) }
    var pendingCameraStartsAutoDescribe by remember { mutableStateOf<Boolean?>(null) }
    var automaticQuietUntil by remember { mutableLongStateOf(0L) }

    val cameraSettings = remember {
        AtomicReference(CameraAnalysisSettings(sensitivity, automaticAlerts, stepEstimates))
    }
    SideEffect {
        cameraSettings.set(
            CameraAnalysisSettings(
                confidenceThreshold = sensitivity,
                automaticAlerts = automaticAlerts && autoDescribeStartedAt == null,
                stepEstimates = stepEstimates,
                autoDescribe = autoDescribeStartedAt != null,
                manualRequestAt = descriptionRequestedAt
            )
        )
    }

    DisposableEffect(accessibility, voice) {
        val listener = AccessibilityManager.TouchExplorationStateChangeListener { enabled ->
            touchExploration = enabled
            if (enabled) voice.stop()
        }
        accessibility?.addTouchExplorationStateChangeListener(listener)
        onDispose { accessibility?.removeTouchExplorationStateChangeListener(listener) }
    }

    fun speakAppMessage(message: String) {
        if (!touchExploration) voice.speak(message)
    }

    fun stopAutoDescribe() {
        autoDescribeStartedAt = null
        automaticSceneDescription.reset()
        voice.stopAutomaticDescription()
    }

    fun resetCameraResult() {
        stopAutoDescribe()
        cameraReady = false
        descriptionRequestedAt = null
        descriptionFeedback = null
        lastDescription = null
        repeatRequestedAt = null
        automaticQuietUntil = 0L
    }

    fun queueDescription() {
        if (descriptionRequestedAt != null) return
        descriptionFeedback = null
        lastDescription = null
        repeatRequestedAt = null
        voice.stop()
        val requestedAt = SystemClock.elapsedRealtimeNanos()
        cameraSettings.updateAndGet { it.copy(manualRequestAt = requestedAt) }
        descriptionRequestedAt = requestedAt
    }

    fun startAutoDescribe() {
        automaticSceneDescription.reset()
        repeatRequestedAt = null
        lastDescription = null
        descriptionFeedback = null
        autoDescribeStartedAt = SystemClock.elapsedRealtimeNanos()
    }

    fun automaticSpeechAllowed(): Boolean =
        cameraActive && !cameraPaused && descriptionRequestedAt == null &&
            repeatRequestedAt == null && SystemClock.elapsedRealtime() >= automaticQuietUntil &&
            !voice.isSpeaking && lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)

    fun startWithPermission(autoDescribe: Boolean) {
        resetCameraResult()
        cameraPermissionDenied = false
        cameraActive = true
        cameraPaused = false
        cameraStatus = "Starting camera…"
        if (autoDescribe) {
            voice.stop()
            startAutoDescribe()
        } else {
            queueDescription()
        }
    }

    val cameraPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        val startsAutoDescribe = pendingCameraStartsAutoDescribe ?: return@rememberLauncherForActivityResult
        pendingCameraStartsAutoDescribe = null
        if (granted) {
            startWithPermission(startsAutoDescribe)
        } else {
            cameraPermissionDenied = true
            cameraStatus = "Camera permission was not allowed. Enable it in Android Settings."
            speakAppMessage(cameraStatus)
        }
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME && cameraPermissionDenied &&
                ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
            ) {
                cameraPermissionDenied = false
                cameraStatus = "Camera is off. Select Describe view to start."
            }
            if (event == Lifecycle.Event.ON_STOP) {
                cameraActive = false
                cameraPaused = false
                resetCameraResult()
                cameraStatus = "Camera is off."
                cameraRunner.stop()
                voice.stop()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    DisposableEffect(cameraRunner) {
        onDispose { cameraRunner.stop() }
    }
    LaunchedEffect(Unit) {
        delay(700)
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) &&
            !cameraActive && pendingCameraStartsAutoDescribe == null && !cameraPermissionDenied && !touchExploration
        ) {
            voice.speakGuideOnLaunch(GuideInstructions)
        }
    }

    LaunchedEffect(autoDescribeStartedAt, cameraReady) {
        val startedAt = autoDescribeStartedAt ?: return@LaunchedEffect
        if (cameraReady) return@LaunchedEffect
        delay(STARTUP_WAIT_MS)
        if (autoDescribeStartedAt == startedAt && !cameraReady) {
            stopAutoDescribe()
            val message = "Auto describe stopped because recognition couldn’t start. Try again."
            descriptionFeedback = message
            speakAppMessage(message)
        }
    }

    LaunchedEffect(descriptionRequestedAt, cameraActive, cameraPaused, cameraReady) {
        val requestedAt = descriptionRequestedAt ?: return@LaunchedEffect
        if (!cameraActive || cameraPaused) return@LaunchedEffect
        if (!cameraReady) {
            delay(STARTUP_WAIT_MS)
            if (descriptionRequestedAt == requestedAt && cameraActive && !cameraPaused && !cameraReady) {
                val message = "Recognition is taking longer than expected. Select Describe view to try again."
                descriptionFeedback = message
                descriptionRequestedAt = null
                speakAppMessage(message)
                automaticQuietUntil = SystemClock.elapsedRealtime() + MANUAL_DESCRIPTION_QUIET_MS
            }
            return@LaunchedEffect
        }
        val detections = cameraRunner.awaitNextDetections(requestedAt)
        if (descriptionRequestedAt != requestedAt || !cameraActive || cameraPaused) return@LaunchedEffect
        if (detections == null) {
            val message = "A fresh camera result is unavailable. Try describing the view again."
            descriptionFeedback = message
            speakAppMessage(message)
        } else {
            val description = SceneDescription.make(
                detections,
                includeStepEstimates = cameraSettings.get().stepEstimates
            )
            descriptionFeedback = null
            lastDescription = description
            speakAppMessage(description)
            if (autoDescribeStartedAt != null) automaticSceneDescription.noteManualDescription(detections)
        }
        automaticQuietUntil = SystemClock.elapsedRealtime() + MANUAL_DESCRIPTION_QUIET_MS
        descriptionRequestedAt = null
    }

    LaunchedEffect(repeatRequestedAt) {
        val requestedAt = repeatRequestedAt ?: return@LaunchedEffect
        val description = lastDescription ?: return@LaunchedEffect
        // Give the live region a different value before repeating the same text.
        delay(300)
        if (repeatRequestedAt == requestedAt && descriptionRequestedAt == null) {
            descriptionFeedback = null
            repeatRequestedAt = null
            speakAppMessage(description)
            automaticQuietUntil = SystemClock.elapsedRealtime() + MANUAL_DESCRIPTION_QUIET_MS
        }
    }

    val startCamera = { autoDescribe: Boolean ->
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startWithPermission(autoDescribe)
        } else if (pendingCameraStartsAutoDescribe == null) {
            pendingCameraStartsAutoDescribe = autoDescribe
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    fun describeView() {
        if (!lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) return
        if (!cameraActive) {
            startCamera(false)
            return
        }
        if (cameraPaused) {
            cameraPaused = false
            cameraStatus = "Resuming camera…"
        }
        queueDescription()
    }

    MaterialTheme(colorScheme = lightColorScheme(
        primary = Charcoal,
        onPrimary = Color.White,
        background = Beige,
        onBackground = Ink,
        surface = Sand,
        onSurface = Ink
    )) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(Beige)
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .verticalScroll(rememberScrollState())
                .semantics { isTraversalGroup = true }
                .padding(horizontal = 14.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Header(cameraActive && !cameraPaused)
            ActionButton(
                "Describe view",
                Modifier
                    .fillMaxWidth()
                    .heightIn(min = 80.dp)
                    .semantics {
                        traversalIndex = -1f
                        stateDescription = when {
                            cameraPaused -> "Resume camera"
                            !cameraActive -> "Start camera"
                            descriptionRequestedAt != null -> "Describing"
                            else -> "Camera on"
                        }
                    },
                onClick = ::describeView
            )

            ActionButton(
                if (autoDescribeStartedAt != null) "Stop auto describe" else "Start auto describe",
                Modifier.fillMaxWidth()
            ) {
                when {
                    autoDescribeStartedAt != null -> {
                        stopAutoDescribe()
                        if (descriptionRequestedAt == null && repeatRequestedAt == null) {
                            val message = "Automatic descriptions are off. The camera is still on."
                            descriptionFeedback = message
                            if (!touchExploration) voice.speakWhenIdle(message)
                        }
                    }
                    !cameraActive -> startCamera(true)
                    else -> {
                        if (cameraPaused) {
                            cameraPaused = false
                            cameraStatus = "Resuming camera…"
                        }
                        startAutoDescribe()
                    }
                }
            }

            if (cameraActive) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    ActionButton("Stop camera", Modifier.weight(1f)) {
                        resetCameraResult()
                        cameraActive = false
                        cameraPaused = false
                        cameraStatus = "Camera is off."
                        cameraRunner.stop()
                        voice.stop()
                    }
                    if (!cameraPaused) {
                        ActionButton("Pause camera", Modifier.weight(1f)) {
                            resetCameraResult()
                            cameraPaused = true
                            cameraStatus = "Camera paused. Select Describe view to resume."
                            cameraRunner.stop()
                            voice.stop()
                        }
                    }
                }
            }

            val feedback = descriptionFeedback ?: when {
                repeatRequestedAt != null -> "Repeating description."
                descriptionRequestedAt != null && cameraReady -> "Describing view…"
                autoDescribeStartedAt != null && cameraReady && lastDescription == null ->
                    "Auto describe is on. Waiting for a stable view."
                else -> lastDescription ?: cameraStatus
            }
            Text(
                feedback,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { if (touchExploration) liveRegion = LiveRegionMode.Polite },
                textAlign = TextAlign.Center,
                color = Ink
            )
            if (lastDescription != null) {
                ActionButton("Repeat last description", Modifier.fillMaxWidth()) {
                    descriptionFeedback = null
                    repeatRequestedAt = SystemClock.elapsedRealtimeNanos()
                }
            }

            if (cameraPermissionDenied) {
                ActionButton("Open camera settings", Modifier.fillMaxWidth()) {
                    val settingsIntent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                        data = Uri.fromParts("package", context.packageName, null)
                    }
                    context.startActivity(settingsIntent)
                }
            }

            CameraPanel(
                active = cameraActive && !cameraPaused,
                onDescribe = ::describeView,
                paused = cameraPaused,
                runner = cameraRunner,
                settings = { cameraSettings.get() },
                onStatus = { message ->
                    val isFatal = message.startsWith("Camera could not") ||
                        message.startsWith("Model could not") ||
                        message.startsWith("Recognition could not")
                    if (isFatal) {
                        cameraActive = false
                        cameraPaused = false
                        resetCameraResult()
                        voice.stop()
                    }
                    cameraStatus = message
                    if (isFatal) {
                        speakAppMessage(message)
                    } else if (message == "Object recognition is ready." || message == "Object recognition resumed.") {
                        cameraReady = true
                    }
                },
                onHazard = { message ->
                    when {
                        !automaticAlerts || autoDescribeStartedAt != null || !automaticSpeechAllowed() -> false
                        touchExploration -> {
                            descriptionFeedback = if (descriptionFeedback == message) "Visible again. $message" else message
                            automaticQuietUntil = SystemClock.elapsedRealtime() + MANUAL_DESCRIPTION_QUIET_MS
                            true
                        }
                        else -> voice.speakAutomaticDescription(message)
                    }
                },
                onFrameAnalyzed = { analyzedAt, detections ->
                    val autoStartedAt = autoDescribeStartedAt
                    if (autoStartedAt != null && analyzedAt >= autoStartedAt && cameraActive && !cameraPaused) {
                        automaticSceneDescription.onSample(analyzedAt, detections) { description ->
                            if (!automaticSpeechAllowed() || (voice.isPreparing && !touchExploration && !voice.isMuted)) {
                                false
                            } else {
                                descriptionFeedback = null
                                val message = if (lastDescription == description) "Visible again. $description" else description
                                lastDescription = message
                                if (!touchExploration) voice.speakAutomaticDescription(message)
                                true
                            }
                        }
                    }
                }
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(Sand)
                    .padding(8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                ActionButton("Volume +", Modifier.weight(1f)) { voice.adjustVolume(0.1f, announce = !touchExploration) }
                Text(
                    "${voice.volumePercent}%",
                    modifier = Modifier.semantics {
                        contentDescription = "Speech volume ${voice.volumePercent} percent"
                        if (touchExploration) liveRegion = LiveRegionMode.Polite
                    },
                    textAlign = TextAlign.Center,
                    fontWeight = FontWeight.Bold
                )
                ActionButton("Volume −", Modifier.weight(1f)) { voice.adjustVolume(-0.1f, announce = !touchExploration) }
            }

            Text(
                voice.status,
                modifier = Modifier.fillMaxWidth(),
                textAlign = TextAlign.Center,
                color = Ink.copy(alpha = 0.72f),
                fontSize = 13.sp
            )
            if (voice.voiceChoiceNote.isNotEmpty()) {
                Text(
                    voice.voiceChoiceNote,
                    modifier = Modifier.fillMaxWidth(),
                    textAlign = TextAlign.Center,
                    color = Ink
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                ActionButton("How to use", Modifier.weight(1f)) {
                    descriptionFeedback = GuideInstructions
                    speakAppMessage(GuideInstructions)
                }
                ActionButton(
                    if (voice.isMuted) "Enable voice" else "Mute voice",
                    Modifier.weight(1f)
                ) { voice.toggleMute(announce = !touchExploration) }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(Sand)
                    .padding(8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                VoiceButton(Speaker.FEMALE, selected = voice.speaker == Speaker.FEMALE, modifier = Modifier.weight(1f)) {
                    voice.selectSpeaker(Speaker.FEMALE, announce = !touchExploration)
                }
                VoiceButton(Speaker.MALE, selected = voice.speaker == Speaker.MALE, modifier = Modifier.weight(1f)) {
                    voice.selectSpeaker(Speaker.MALE, announce = !touchExploration)
                }
            }

            if (voice.voiceChoiceNote.isEmpty()) {
                Text(
                    "${voice.speaker.title} · ${voice.voiceName}",
                    modifier = Modifier.fillMaxWidth(),
                    textAlign = TextAlign.Center,
                    color = Ink
                )
            }

            Surface(
                color = Sand,
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        if (settingsExpanded) "Hide settings" else "More settings",
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(role = Role.Button) { settingsExpanded = !settingsExpanded }
                            .heightIn(min = 48.dp)
                            .padding(vertical = 12.dp),
                        fontWeight = FontWeight.SemiBold
                    )
                    if (settingsExpanded) {
                        HorizontalDivider(color = Charcoal.copy(alpha = 0.16f))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Recognition confidence threshold", modifier = Modifier.weight(1f))
                            Text("${"%.2f".format(sensitivity)}", fontWeight = FontWeight.Bold)
                        }
                        Slider(
                            value = sensitivity,
                            onValueChange = {
                                sensitivity = it
                                preferences.edit { putFloat("sensitivity", it) }
                            },
                            valueRange = 0.2f..0.5f,
                            steps = 5,
                            modifier = Modifier.semantics { contentDescription = "Recognition confidence threshold" }
                        )
                        Text("Higher values filter out more uncertain detections.", fontSize = 14.sp)
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Automatic important-object alerts", modifier = Modifier.weight(1f))
                            Switch(
                                checked = automaticAlerts,
                                onCheckedChange = {
                                    automaticAlerts = it
                                    if (!it && autoDescribeStartedAt == null) voice.stopAutomaticDescription()
                                    preferences.edit { putBoolean("automaticAlerts", it) }
                                },
                                modifier = Modifier.semantics { contentDescription = "Automatic important-object alerts" }
                            )
                        }
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Approximate distances in steps", modifier = Modifier.weight(1f))
                            Switch(
                                checked = stepEstimates,
                                onCheckedChange = {
                                    stepEstimates = it
                                    preferences.edit { putBoolean("stepEstimates", it) }
                                },
                                modifier = Modifier.semantics { contentDescription = "Approximate distances in steps" }
                            )
                        }
                        if (stepEstimates) {
                            Text(
                                "Step estimates depend on typical object sizes and can be inaccurate.",
                                fontSize = 12.sp,
                                color = Ink.copy(alpha = 0.70f)
                            )
                        }
                    }
                }
            }
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun Header(cameraActive: Boolean) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Text(
            "VisionGuide AI",
            modifier = Modifier.weight(1f).semantics { heading() },
            fontSize = 26.sp,
            fontWeight = FontWeight.Bold,
            color = Ink
        )
        Box(
            Modifier
                .width(14.dp)
                .height(14.dp)
                .clip(RoundedCornerShape(50))
                .background(if (cameraActive) Color(0xFF41955C) else Color(0xFFFF8A00))
        )
    }
}

@Composable
private fun CameraPanel(
    active: Boolean,
    onDescribe: () -> Unit,
    paused: Boolean,
    runner: CameraRunner,
    settings: () -> CameraAnalysisSettings,
    onStatus: (String) -> Unit,
    onHazard: (String) -> Boolean,
    onFrameAnalyzed: (Long, List<Detection>?) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember(context) {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
            scaleType = PreviewView.ScaleType.FIT_CENTER
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
        }
    }
    val currentStatus by rememberUpdatedState(onStatus)
    val currentHazard by rememberUpdatedState(onHazard)
    val currentFrameAnalyzed by rememberUpdatedState(onFrameAnalyzed)

    DisposableEffect(active, lifecycleOwner) {
        if (active) {
            runner.start(
                previewView = previewView,
                lifecycleOwner = lifecycleOwner,
                settings = settings,
                onStatus = { currentStatus(it) },
                onHazard = { currentHazard(it) },
                onFrameAnalyzed = { analyzedAt, detections -> currentFrameAnalyzed(analyzedAt, detections) }
            )
        } else {
            runner.stop()
        }
        onDispose { runner.stop() }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(260.dp)
            .clip(RoundedCornerShape(24.dp))
            .background(Charcoal)
            .clickable(onClick = onDescribe)
            .clearAndSetSemantics { hideFromAccessibility() }
    ) {
        if (active) {
            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Brush.verticalGradient(listOf(Color.Transparent, Color.Black.copy(alpha = 0.70f))))
            ) {
                Text(
                    "Tap to describe",
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 20.dp),
                    textAlign = TextAlign.Center,
                    color = Color.White,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        } else {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(26.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    if (paused) "Tap to resume and describe" else "Tap to start and describe",
                    textAlign = TextAlign.Center,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 23.sp,
                    color = Color.White
                )
            }
        }
    }
}

@Composable
private fun ActionButton(title: String, modifier: Modifier = Modifier, enabled: Boolean = true, onClick: () -> Unit) {
    Button(
        onClick = onClick,
        enabled = enabled,
        modifier = modifier.heightIn(min = 58.dp),
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp),
        shape = RoundedCornerShape(16.dp),
        colors = ButtonDefaults.buttonColors(containerColor = Charcoal, contentColor = Color.White)
    ) {
        Text(title, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
    }
}

@Composable
private fun VoiceButton(speaker: Speaker, selected: Boolean, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Button(
        onClick = onClick,
        modifier = modifier
            .heightIn(min = 58.dp)
            .semantics { this.selected = selected },
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp),
        shape = RoundedCornerShape(15.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = if (selected) Color(0xFF55585B) else Charcoal,
            contentColor = Color.White
        )
    ) {
        Text(speaker.title, fontWeight = FontWeight.SemiBold)
    }
}
