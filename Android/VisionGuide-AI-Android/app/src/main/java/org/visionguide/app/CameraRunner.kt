package org.visionguide.app

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Size
import android.util.SizeF
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan

private data class CameraOptics(
    val sensorWidth: Float,
    val sensorHeight: Float,
    val focalLength: Float
)

private data class AnalyzedFrame(val requestAt: Long, val detections: List<Detection>)

// CameraX may dispatch a final frame even after clearAnalyzer(). Use one serial
// queue across sessions, so that a new model never opens before its predecessor
// closes and late frames still reach their finally block. The thread expires idle.
private val inferenceQueue = ThreadPoolExecutor(
    0, 1, 15L, TimeUnit.SECONDS, LinkedBlockingQueue()
) { runnable ->
    Thread(runnable, "VisionGuide-inference").apply { priority = Thread.NORM_PRIORITY - 1 }
}

private const val MAX_SAMPLE_AGE_MS = 4_000L
private const val FRAME_TIMEOUT_MS = 8_000L

internal data class CameraAnalysisSettings(
    val confidenceThreshold: Float,
    val automaticAlerts: Boolean,
    val stepEstimates: Boolean,
    val autoDescribe: Boolean = false,
    val manualRequestAt: Long? = null
)

class CameraRunner(context: Context) {
    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var active = false
    @Volatile private var generation = 0
    private val latestFrame = MutableStateFlow<AnalyzedFrame?>(null)
    private var provider: ProcessCameraProvider? = null
    private var analysisUseCase: ImageAnalysis? = null
    private var previewUseCase: Preview? = null
    private var watchdog: Runnable? = null
    private var worker: AnalysisWorker? = null

    internal fun start(
        previewView: PreviewView,
        lifecycleOwner: LifecycleOwner,
        settings: () -> CameraAnalysisSettings,
        onStatus: (String) -> Unit,
        onHazard: (String) -> Boolean,
        onFrameAnalyzed: (Long, List<Detection>?) -> Unit
    ) {
        if (active) return
        active = true
        val sessionGeneration = ++generation
        latestFrame.value = null
        fun fail(message: String) {
            if (!isCurrent(sessionGeneration)) return
            stop()
            onStatus(message)
        }
        onStatus("Starting camera…")
        val startupTimeout = Runnable { fail("Camera could not start in time. Try again.") }
        watchdog = startupTimeout
        mainHandler.postDelayed(startupTimeout, 15_000L)
        val future = try {
            ProcessCameraProvider.getInstance(appContext)
        } catch (error: Exception) {
            fail("Camera could not start: ${error.message ?: "check camera permission"}")
            return
        }
        try {
            future.addListener({
                if (!isCurrent(sessionGeneration)) return@addListener
                try {
                    val cameraProvider = future.get()
                    provider = cameraProvider
                    val selector = ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(640, 480),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                            )
                        )
                        .build()
                    val preview = Preview.Builder()
                        .setResolutionSelector(selector)
                        .build()
                        .also { it.surfaceProvider = previewView.surfaceProvider }
                    val analysis = ImageAnalysis.Builder()
                        .setResolutionSelector(selector)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    previewUseCase = preview
                    analysisUseCase = analysis
                    val camera = cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis
                    )
                    val cameraOptics = getCameraOptics(camera.cameraInfo)
                    val analysisWorker = AnalysisWorker(appContext)
                    worker = analysisWorker
                    val alerts = ImportantObjectAlerts()
                    val lastFrameMs = AtomicLong()
                    var lastInferenceTime = 0L
                    var completedManualRequestAt: Long? = null
                    var lastPrioritizedRequestAt: Long? = null
                    var previouslyAlerting = false
                    var consecutiveErrors = 0
                    onStatus("Camera is on. Loading object recognition…")
                    val analyzer = ImageAnalysis.Analyzer { imageProxy ->
                        val analysisStartedAt = SystemClock.elapsedRealtimeNanos()
                        try {
                            if (!isCurrent(sessionGeneration)) return@Analyzer
                            val now = SystemClock.elapsedRealtime()
                            lastFrameMs.set(now)
                            val currentSettings = settings()
                            if (previouslyAlerting && !currentSettings.automaticAlerts) {
                                mainHandler.post { alerts.reset() }
                            }
                            previouslyAlerting = currentSettings.automaticAlerts
                            val manualRequestAt = currentSettings.manualRequestAt?.takeUnless {
                                it == completedManualRequestAt
                            }
                            if (manualRequestAt == null && !currentSettings.automaticAlerts && !currentSettings.autoDescribe) {
                                return@Analyzer
                            }
                            val prioritizeManual = manualRequestAt != null && manualRequestAt != lastPrioritizedRequestAt
                            if (!prioritizeManual && now - lastInferenceTime < 400L) return@Analyzer
                            if (prioritizeManual) lastPrioritizedRequestAt = manualRequestAt
                            lastInferenceTime = now
                            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                            val verticalFieldOfView =
                                if (currentSettings.stepEstimates && (manualRequestAt != null || currentSettings.automaticAlerts)) {
                                    val crop = imageProxy.cropRect
                                    val sideways = rotationDegrees == 90 || rotationDegrees == 270
                                    val fullHeight = if (sideways) imageProxy.width else imageProxy.height
                                    val croppedHeight = if (sideways) crop.width() else crop.height()
                                    val cropRatio = if (fullHeight > 0) croppedHeight.toFloat() / fullHeight else 1f
                                    getVerticalFieldOfViewDegrees(cameraOptics, rotationDegrees, cropRatio)
                                } else {
                                    null
                                }

                            val result = analysisWorker.analyze(
                                imageProxy,
                                rotationDegrees,
                                verticalFieldOfView,
                                currentSettings.confidenceThreshold
                            )
                            val recovered = consecutiveErrors > 0
                            consecutiveErrors = 0
                            completedManualRequestAt = manualRequestAt ?: completedManualRequestAt
                            mainHandler.post {
                                if (!isCurrent(sessionGeneration)) return@post
                                val current = settings()
                                val deliveredAt = SystemClock.elapsedRealtime()
                                val fresh = deliveredAt - now <= MAX_SAMPLE_AGE_MS
                                if (recovered) onStatus("Object recognition resumed.")
                                if (fresh && manualRequestAt != null && manualRequestAt == current.manualRequestAt) {
                                    latestFrame.value = AnalyzedFrame(manualRequestAt, result)
                                }
                                if (currentSettings.autoDescribe && current.autoDescribe) {
                                    onFrameAnalyzed(analysisStartedAt, result.takeIf { fresh })
                                }
                                if (currentSettings.automaticAlerts && current.automaticAlerts &&
                                    current.confidenceThreshold == currentSettings.confidenceThreshold &&
                                    current.stepEstimates == currentSettings.stepEstimates
                                ) {
                                    alerts.onSample(result, current.confidenceThreshold, now, deliveredAt, onHazard)
                                } else if (currentSettings.automaticAlerts) {
                                    alerts.reset()
                                }
                            }
                        } catch (error: Exception) {
                            val failures = ++consecutiveErrors
                            mainHandler.post {
                                if (!isCurrent(sessionGeneration)) return@post
                                alerts.reset()
                                onFrameAnalyzed(analysisStartedAt, null)
                                if (failures >= 3) {
                                    fail("Recognition could not continue. Restart the camera.")
                                } else if (failures == 1) {
                                    onStatus("Recognition issue. Retrying…")
                                }
                            }
                        } finally {
                            imageProxy.close()
                        }
                    }
                    inferenceQueue.execute {
                        if (!isCurrent(sessionGeneration)) return@execute
                        try {
                            analysisWorker.prepare()
                        } catch (error: Exception) {
                            mainHandler.post { fail("Model could not load: ${error.message ?: "check the app files"}") }
                            return@execute
                        } catch (error: LinkageError) {
                            mainHandler.post { fail("Model could not load on this device.") }
                            return@execute
                        }
                        // Attaching after prepare avoids queuing the first frame behind
                        // model initialization and describing a view several seconds old.
                        mainHandler.post {
                            if (!isCurrent(sessionGeneration)) return@post
                            mainHandler.removeCallbacks(startupTimeout)
                            lastFrameMs.set(SystemClock.elapsedRealtime())
                            val frameCheck = object : Runnable {
                                override fun run() {
                                    if (!isCurrent(sessionGeneration)) return
                                    val elapsed = SystemClock.elapsedRealtime() - lastFrameMs.get()
                                    if (elapsed >= FRAME_TIMEOUT_MS) {
                                        fail("Camera could not provide live images. Close other camera apps and try again.")
                                    } else {
                                        mainHandler.postDelayed(this, FRAME_TIMEOUT_MS - elapsed)
                                    }
                                }
                            }
                            watchdog = frameCheck
                            mainHandler.postDelayed(frameCheck, FRAME_TIMEOUT_MS)
                            try {
                                analysis.setAnalyzer(inferenceQueue, analyzer)
                                onStatus("Object recognition is ready.")
                            } catch (error: Exception) {
                                fail("Camera could not start analysis. Try again.")
                            }
                        }
                    }
                } catch (error: Exception) {
                    fail("Camera could not start: ${error.message ?: "check camera permission"}")
                }
            }, ContextCompat.getMainExecutor(appContext))
        } catch (error: Exception) {
            fail("Camera could not start: ${error.message ?: "check camera permission"}")
        }
    }

    fun stop() {
        active = false
        generation += 1
        latestFrame.value = null
        watchdog?.let { mainHandler.removeCallbacks(it) }
        watchdog = null
        runCatching { analysisUseCase?.clearAnalyzer() }
        val useCases = listOfNotNull(previewUseCase, analysisUseCase)
        if (useCases.isNotEmpty()) runCatching { provider?.unbind(*useCases.toTypedArray()) }
        previewUseCase = null
        analysisUseCase = null
        provider = null
        worker?.let { oldWorker -> inferenceQueue.execute { runCatching { oldWorker.close() } } }
        worker = null
    }

    private fun isCurrent(sessionGeneration: Int): Boolean =
        active && generation == sessionGeneration

    suspend fun awaitNextDetections(requestedAt: Long): List<Detection>? {
        val frame = withTimeoutOrNull(MAX_SAMPLE_AGE_MS) {
            latestFrame.filterNotNull().first { it.requestAt == requestedAt }
        }
        return frame?.detections
    }

    private fun getVerticalFieldOfViewDegrees(
        optics: CameraOptics?,
        rotationDegrees: Int,
        cropHeightRatio: Float
    ): Float? {
        if (optics == null || cropHeightRatio <= 0f) return null
        val sensorDimension = if (rotationDegrees == 90 || rotationDegrees == 270) {
            optics.sensorWidth
        } else {
            optics.sensorHeight
        }
        val croppedSensorDimension = sensorDimension * cropHeightRatio.coerceIn(0f, 1f)
        return Math.toDegrees(2.0 * atan(croppedSensorDimension / (2.0 * optics.focalLength))).toFloat()
            .takeIf { it in 20f..100f }
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun getCameraOptics(cameraInfo: androidx.camera.core.CameraInfo): CameraOptics? {
        return runCatching {
            val camera2 = Camera2CameraInfo.from(cameraInfo)
            val physicalSize: SizeF = camera2.getCameraCharacteristic(
                CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE
            ) ?: return null
            val focalLength = camera2.getCameraCharacteristic(
                CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS
            )?.firstOrNull() ?: return null
            if (physicalSize.width <= 0f || physicalSize.height <= 0f || focalLength <= 0f) return null
            CameraOptics(physicalSize.width, physicalSize.height, focalLength)
        }.getOrNull()
    }
}

private class AnalysisWorker(private val context: Context) : AutoCloseable {
    private var detector: OnnxDetector? = null

    fun prepare() {
        detector = OnnxDetector(context)
    }

    fun analyze(
        image: ImageProxy,
        rotationDegrees: Int,
        verticalFieldOfViewDegrees: Float?,
        sensitivity: Float
    ): List<Detection> = checkNotNull(detector).detect(
        image, rotationDegrees, verticalFieldOfViewDegrees, sensitivity
    )

    override fun close() {
        detector?.close()
        detector = null
    }
}

// Accessed only from the main thread. A declined announcement (e.g. active
// manual speech) remains eligible on the next confirmed frame.
internal class ImportantObjectAlerts {
    private val recentHazards = HashMap<String, Int>()
    private val announcedHazards = HashSet<String>()
    private val hazardLastSeen = HashMap<String, Long>()
    private var lastHazardAnnouncement: Long? = null
    private var lastSample: Long? = null

    fun reset() {
        recentHazards.clear()
        announcedHazards.clear()
        hazardLastSeen.clear()
        lastSample = null
        lastHazardAnnouncement = null
    }

    fun onSample(
        detections: List<Detection>,
        sensitivity: Float,
        sampledAt: Long,
        now: Long,
        onHazard: (String) -> Boolean
    ) {
        if (now - sampledAt !in 0L..MAX_SAMPLE_AGE_MS) {
            recentHazards.clear()
            return
        }
        if (lastSample?.let { sampledAt - it !in 1L..2_000L } == true) {
            recentHazards.clear()
        }
        lastSample = sampledAt
        val expired = hazardLastSeen.filterValues { now - it >= 5_000L }.keys
        expired.forEach { key ->
            hazardLastSeen.remove(key)
            recentHazards.remove(key)
            announcedHazards.remove(key)
        }
        val minimumHazardConfidence = maxOf(sensitivity, 0.45f)
        val urgent = detections.filter {
            it.priority <= 2 && it.confidence >= minimumHazardConfidence
        }
        val seen = HashSet<String>()
        urgent.forEach { detection ->
            val key = detection.groupKey
            seen += key
            hazardLastSeen[key] = now
        }
        seen.forEach { key ->
            recentHazards[key] = minOf(3, (recentHazards[key] ?: 0) + 1)
        }
        recentHazards.keys.retainAll(seen)
        if (lastHazardAnnouncement?.let { now - it < 2_500L } == true) return

        val candidate = urgent.firstOrNull { detection ->
            val key = detection.groupKey
            (recentHazards[key] ?: 0) >= 3 && key !in announcedHazards
        } ?: return
        val objectName = when (candidate.label) {
            "person" -> "A person"
            "stairs" -> "Stairs"
            else -> {
                val first = candidate.label.firstOrNull()?.lowercaseChar()
                val article = if (first != null && first in "aeiou") "An" else "A"
                "$article ${candidate.label}"
            }
        }
        val distance = candidate.steps?.takeIf { urgent.count { it.groupKey == candidate.groupKey } == 1 }?.let { ", roughly ${it.first} to ${it.last} steps away" }.orEmpty()
        val verb = if (candidate.label == "stairs") "have appeared" else "has appeared"
        val message = "$objectName $verb ${SceneDescription.location(candidate)}$distance."
        val key = candidate.groupKey
        if (onHazard(message)) {
            announcedHazards += key
            lastHazardAnnouncement = now
        }
    }
}
