package org.visionguide.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ImportantObjectAlertsTest {
    private val tracker = ImportantObjectAlerts()
    private val car = Detection("car", .8f, NormalizedBox(.1f, .2f, .3f, .6f), 3..6)
    private val messages = mutableListOf<String>()

    private fun sample(
        time: Long, objects: List<Detection> = listOf(car), accepted: Boolean = true, delay: Long = 0
    ) {
        tracker.onSample(objects, .25f, time, time + delay) {
            messages += it
            accepted
        }
    }

    @Test fun declinedSpeechRetriesUntilAcceptedThenStaysQuiet() {
        sample(0)
        sample(400)
        assertTrue(messages.isEmpty())
        sample(800, accepted = false)
        sample(1200)
        sample(1600)
        assertEquals(2, messages.size)
        assertEquals(messages[0], messages[1])
    }

    @Test fun staleMissingOrWeakSamplesBreakTheStreak() {
        sample(0)
        sample(400)
        sample(800, delay = 4500)
        sample(5400)
        sample(5800)
        sample(6200, listOf(car.copy(confidence = .44f)))
        sample(6600)
        sample(7000)
        sample(7400, emptyList())
        sample(7800)
        sample(8200)
        sample(11000)
        sample(11400)
        assertTrue(messages.isEmpty())
        sample(11800)
        assertEquals(1, messages.size)
    }

    @Test fun duplicateObjectsDoNotMultiplySamplesOrGiveOneDistanceForBoth() {
        val pair = listOf(car, car.copy(steps = 7..10))
        sample(0, pair)
        sample(400, pair)
        assertTrue(messages.isEmpty())
        sample(800, pair)
        assertEquals(1, messages.size)
        assertTrue("steps" !in messages.single())
    }

    @Test fun disappearingThenReturningNeedsThreeNewSamples() {
        sample(0)
        sample(400)
        sample(800)
        sample(1200, emptyList())
        sample(6000)
        sample(6400)
        assertEquals(1, messages.size)
        sample(6800)
        assertEquals(2, messages.size)
    }
}
