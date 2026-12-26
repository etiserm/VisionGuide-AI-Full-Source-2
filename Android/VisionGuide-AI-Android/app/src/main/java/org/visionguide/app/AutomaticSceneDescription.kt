package org.visionguide.app

import android.os.SystemClock
import java.util.concurrent.TimeUnit

private const val REQUIRED_SAMPLES = 3
private val AnnouncementInterval = TimeUnit.SECONDS.toNanos(8)
private val MinimumStableDuration = TimeUnit.MILLISECONDS.toNanos(600)
private val MaximumSampleAge = TimeUnit.SECONDS.toNanos(4)

internal class AutomaticSceneDescription(
    private val clockNanos: () -> Long = SystemClock::elapsedRealtimeNanos
) {
    private var candidate: List<String>? = null
    private var matchingSamples = 0
    private var candidateSince = 0L
    private var lastSampleAt = 0L
    private var lastAnnounced: List<String>? = null
    private var lastAnnouncementAt: Long? = null

    fun reset() {
        candidate = null
        matchingSamples = 0
        candidateSince = 0L
        lastSampleAt = 0L
        lastAnnounced = null
        lastAnnouncementAt = null
    }

    fun noteManualDescription(detections: List<Detection>) {
        matchingSamples = 0
        lastAnnounced = signature(SceneDescription.dominantObjects(detections))
        lastAnnouncementAt = clockNanos()
    }

    fun onSample(startedAt: Long, detections: List<Detection>?, announce: (String) -> Boolean) {
        val now = clockNanos()
        if (detections == null || startedAt > now || now - startedAt > MaximumSampleAge) {
            matchingSamples = 0
            return
        }

        val dominantObjects = SceneDescription.dominantObjects(detections)
        val signature = signature(dominantObjects)

        if (matchingSamples > 0 && startedAt <= lastSampleAt) return
        if (matchingSamples == 0 || signature != candidate || startedAt - lastSampleAt > MaximumSampleAge) {
            candidate = signature
            matchingSamples = 0
            candidateSince = startedAt
        }
        lastSampleAt = startedAt
        matchingSamples = (matchingSamples + 1).coerceAtMost(REQUIRED_SAMPLES)
        if (matchingSamples < REQUIRED_SAMPLES || startedAt - candidateSince < MinimumStableDuration) return
        if (signature.isEmpty()) {
            lastAnnounced = null
            return
        }
        if (signature == lastAnnounced) return
        if (lastAnnouncementAt?.let { now - it < AnnouncementInterval } == true) return

        val description = SceneDescription.make(dominantObjects, includeStepEstimates = false)
        if (announce(description)) {
            lastAnnounced = signature
            lastAnnouncementAt = now
        }
    }

    // Sorting keeps detection order irrelevant. Repeated keys preserve counts.
    private fun signature(objects: List<Detection>): List<String> = objects.map { it.groupKey }.sorted()
}
