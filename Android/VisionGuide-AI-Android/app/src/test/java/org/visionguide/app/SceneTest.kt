package org.visionguide.app

import org.junit.Assert.*
import org.junit.Test

class SceneTest {
    private val left = NormalizedBox(.1f, .2f, .3f, .7f)
    private val right = NormalizedBox(.7f, .2f, .9f, .7f)
    private val person = Detection("person", .86f, left, 3..6)
    private val other = person.copy(box = right)
    private var now = 0L
    private val tracker = AutomaticSceneDescription { now }
    private val messages = mutableListOf<String>()

    private fun sample(ms: Long, items: List<Detection>?, delay: Long = 0) {
        now = (ms + delay) * 1_000_000L
        tracker.onSample(ms * 1_000_000L, items) { messages.add(it) }
    }

    private fun stable(ms: Long, vararg items: Detection) {
        for (i in 0..2) sample(ms + 400L * i, items.toList())
    }

    @Test fun zonesAndCountsMatterButBriefJitterDoesNot() {
        stable(0, person)
        sample(1200, listOf(other))
        sample(1600, listOf(person))
        stable(3000, other)
        assertEquals(1, messages.size)
        stable(9000, other)
        stable(18000, other, other)
        assertEquals(3, messages.size)
        assertTrue(messages[0].contains("left"))
        assertTrue(messages[1].contains("right"))
        assertTrue(messages[2].contains("2 people"))
        assertFalse(messages.any { "steps" in it })
    }

    @Test fun interruptedStreakRequiresThreeNewSamplesAndMinimumTime() {
        sample(0, listOf(person))
        sample(400, listOf(person))
        sample(800, null)
        sample(1200, listOf(person), 4100)
        sample(5500, listOf(person))
        sample(5500, listOf(person))
        sample(5700, listOf(person))
        sample(5800, listOf(person))
        assertTrue(messages.isEmpty())
        sample(6150, listOf(person))
        assertEquals(1, messages.size)
    }

    @Test fun manualDescriptionSuppressesAutoUntilStableChangeOrReappearance() {
        tracker.noteManualDescription(listOf(person, other))
        stable(9000, other, person)
        assertTrue(messages.isEmpty())
        stable(11000)
        stable(13000, person, other)
        assertEquals(1, messages.size)
        tracker.reset()
        stable(15000, person)
        assertEquals(2, messages.size)
    }

    @Test fun topThreeGroupsPrioritizeImportantObjects() {
        val scene = listOf("book", "chair", "cup", "car").map { person.copy(label = it) } +
            listOf(person, person, other.copy(label = "bus", confidence = .39f))
        val top = SceneDescription.dominantObjects(scene)
        assertEquals(3, top.map { it.groupKey }.distinct().size)
        assertEquals("car", top.first().label)
        assertEquals(2, top.count { it.label == "person" })
        assertFalse(top.any { it.label == "bus" })
    }

    @Test fun stepsRequireSingleClearUnclippedObjectAndOptics() {
        fun steps(box: NormalizedBox = left, fov: Float? = 60f, confidence: Float = .8f) =
            DistanceEstimator.estimateSteps("person", box, 640, fov, confidence)
        assertNotNull(steps())
        assertNull(steps(fov = null))
        assertNull(steps(confidence = .44f))
        assertNull(steps(confidence = Float.NaN))
        assertNull(steps(left.copy(left = 0f)))
        assertNull(steps(left.copy(bottom = 1f)))
        assertNull(steps(left.copy(bottom = .21f)))
        assertTrue("steps" in SceneDescription.make(listOf(person), true))
        assertFalse("steps" in SceneDescription.make(listOf(person, person), true))
        assertFalse("steps" in SceneDescription.make(listOf(person), false))
    }

    @Test fun weakGuessesDoNotOverrideClearObjectsOrGetStepEstimates() {
        val guess = person.copy(label = "car", confidence = .35f)
        val weaker = other.copy(label = "bus", confidence = .26f)
        assertEquals("Possibly a car on the left.", SceneDescription.make(listOf(weaker, guess), true))
        assertEquals("I can see a person on the right.", SceneDescription.make(listOf(guess, other), false))
        assertTrue(SceneDescription.dominantObjects(listOf(guess, weaker)).isEmpty())
    }

    @Test fun competingLabelsAreFilteredOnlyOnStrongOverlap() {
        val cat = person.copy(label = "cat", confidence = .33f)
        val dog = person.copy(label = "dog", box = left.copy(right = .38f))
        val chair = person.copy(label = "wheelchair")
        val kept = RecognitionFilter.resolve(listOf(cat, dog, cat.copy(box = right), person, chair))
        assertFalse(cat in kept)
        assertEquals(4, kept.size)
        assertTrue(kept.containsAll(listOf(person, chair, dog, cat.copy(box = right))))
    }
}
