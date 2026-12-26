package org.visionguide.app

import android.content.Context
import android.graphics.Rect
import androidx.camera.core.ImageProxy
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

class OnnxDetector(context: Context) : AutoCloseable {
    private val inputSize = 640
    private val env = OrtEnvironment.getEnvironment()
    private val sessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(2)
        setInterOpNumThreads(1)
        // The worker is idle between frames; avoid busy-waiting on battery.
        addConfigEntry("session.intra_op.allow_spinning", "0")
        setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    private val session: OrtSession
    private val inputTensor: OnnxTensor
    private val inputs: Map<String, OnnxTensor>
    private val outputName: String
    private val labels: List<String>
    private val channelSize = inputSize * inputSize
    private val inputValues = FloatArray(3 * channelSize)
    private val inputBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(inputValues.size * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private val normalizedRgb = FloatArray(256) { it / 255f }
    private val sourceXForOutput = IntArray(inputSize)
    private val sourceYForOutput = IntArray(inputSize)
    private var mappedWidth = 0
    private var mappedHeight = 0
    private var contentColumns = IntRange.EMPTY
    private var contentRows = IntRange.EMPTY

    init {
        val loadedSession = try {
            labels = context.assets.open("classes.json").bufferedReader().use { reader ->
                val json = JSONArray(reader.readText())
                List(json.length()) { index -> json.getString(index) }
            }
            // This asset is stored uncompressed in the APK so it can be mapped directly.
            val model = context.assets.openFd("visionguide.onnx").use { asset ->
                asset.createInputStream().use { stream ->
                    stream.channel.map(FileChannel.MapMode.READ_ONLY, asset.startOffset, asset.length)
                }
            }
            env.createSession(model, sessionOptions)
        } catch (error: Throwable) {
            sessionOptions.close()
            throw error
        }
        try {
            val input = loadedSession.inputInfo.values.singleOrNull()
            val output = loadedSession.outputInfo.values.singleOrNull()
            val inputInfo = input?.info as? TensorInfo
            val outputInfo = output?.info as? TensorInfo
            val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            require(input != null && inputInfo?.type == OnnxJavaType.FLOAT && inputInfo.shape.contentEquals(shape)) {
                "Expected a 640 by 640 RGB model."
            }
            require(output != null && outputInfo?.type == OnnxJavaType.FLOAT &&
                outputInfo.shape.let { it.size == 3 && it[0] == 1L && it[2] == 6L }) {
                "Expected a detection model with built-in NMS."
            }
            require(labels.isNotEmpty() && labels.none { it.isBlank() }) { "Object labels are missing." }
            // Ultralytics stores the class map as a Python dictionary in ONNX metadata.
            // Android's JSONObject handles single quotes but needs string keys.
            loadedSession.metadata.customMetadata["names"]?.let { names ->
                val quoted = Regex("""([{,]\s*)(\d+)(\s*:)""").replace(names) {
                    "${it.groupValues[1]}\"${it.groupValues[2]}\"${it.groupValues[3]}"
                }
                val mapping = JSONObject(quoted)
                require(mapping.length() == labels.size && labels.indices.all { mapping.optString(it.toString()) == labels[it] }) {
                    "Object labels do not match the model."
                }
            }
            val tensor = OnnxTensor.createTensor(env, inputBuffer, shape)
            session = loadedSession
            inputTensor = tensor
            inputs = mapOf(input.name to tensor)
            outputName = output.name
        } catch (error: Throwable) {
            runCatching { loadedSession.close() }
            sessionOptions.close()
            throw error
        }
    }

    fun detect(
        image: ImageProxy,
        rotationDegrees: Int,
        verticalFieldOfViewDegrees: Float?,
        sensitivity: Float
    ): List<Detection> {
        val rotation = ((rotationDegrees % 360) + 360) % 360
        val crop = image.cropRect
        val sourceWidth = crop.width()
        val sourceHeight = crop.height()
        require(sourceWidth > 0 && sourceHeight > 0 && rotation % 90 == 0) { "Invalid camera frame." }
        val orientedWidth = if (rotation == 90 || rotation == 270) sourceHeight else sourceWidth
        val orientedHeight = if (rotation == 90 || rotation == 270) sourceWidth else sourceHeight
        val scale = min(inputSize.toFloat() / orientedWidth, inputSize.toFloat() / orientedHeight)
        val contentWidth = orientedWidth * scale
        val contentHeight = orientedHeight * scale
        val padX = (inputSize - contentWidth) / 2f
        val padY = (inputSize - contentHeight) / 2f

        preprocessYuv(image, crop, rotation, orientedWidth, orientedHeight, scale, padX, padY)
        inputBuffer.clear()
        inputBuffer.put(inputValues)
        inputBuffer.flip()

        return session.run(inputs).use { result ->
            val output = result.get(outputName).get() as OnnxTensor
            val values = output.floatBuffer
            val firstValue = values.position()
            val numberOfRows = values.remaining() / 6
            val detections = ArrayList<Detection>(min(numberOfRows, 24))
            for (index in 0 until numberOfRows) {
                val offset = firstValue + index * 6
                val x1 = values.get(offset)
                val y1 = values.get(offset + 1)
                val x2 = values.get(offset + 2)
                val y2 = values.get(offset + 3)
                val confidence = values.get(offset + 4)
                val classValue = values.get(offset + 5)
                if (!confidence.isFinite() || confidence !in 0f..1f || !classValue.isFinite()) continue
                val classIndex = classValue.toInt()
                if (classValue != classIndex.toFloat() || confidence < sensitivity || classIndex !in labels.indices) continue
                if (!x1.isFinite() || !y1.isFinite() || !x2.isFinite() || !y2.isFinite()) continue

                val left = ((x1 - padX) / scale / orientedWidth).coerceIn(0f, 1f)
                val top = ((y1 - padY) / scale / orientedHeight).coerceIn(0f, 1f)
                val right = ((x2 - padX) / scale / orientedWidth).coerceIn(0f, 1f)
                val bottom = ((y2 - padY) / scale / orientedHeight).coerceIn(0f, 1f)
                if (right <= left || bottom <= top) continue

                val label = labels[classIndex]
                val box = NormalizedBox(left, top, right, bottom)
                val steps = DistanceEstimator.estimateSteps(
                    label = label,
                    box = box,
                    frameHeightPixels = orientedHeight,
                    verticalFieldOfViewDegrees = verticalFieldOfViewDegrees,
                    confidence = confidence
                )
                detections += Detection(label, confidence, box, steps)
            }
            RecognitionFilter.resolve(detections).sortedWith(compareBy<Detection> { it.priority }
                .thenByDescending { it.confidence })
        }
    }

    private fun preprocessYuv(
        image: ImageProxy,
        crop: Rect,
        rotation: Int,
        orientedWidth: Int,
        orientedHeight: Int,
        scale: Float,
        padX: Float,
        padY: Float
    ) {
        if (mappedWidth != orientedWidth || mappedHeight != orientedHeight) {
            inputValues.fill(normalizedRgb[114])
            for (index in 0 until inputSize) {
                val x = (index - padX) / scale
                val y = (index - padY) / scale
                sourceXForOutput[index] = if (x >= 0f && x < orientedWidth) x.toInt() else -1
                sourceYForOutput[index] = if (y >= 0f && y < orientedHeight) y.toInt() else -1
            }
            mappedWidth = orientedWidth
            mappedHeight = orientedHeight
            val firstColumn = sourceXForOutput.indexOfFirst { it >= 0 }
            val firstRow = sourceYForOutput.indexOfFirst { it >= 0 }
            contentColumns = if (firstColumn < 0) IntRange.EMPTY
                else firstColumn..sourceXForOutput.indexOfLast { it >= 0 }
            contentRows = if (firstRow < 0) IntRange.EMPTY
                else firstRow..sourceYForOutput.indexOfLast { it >= 0 }
        }
        val planes = image.planes
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val yOffset = yBuffer.position()
        val uOffset = uBuffer.position()
        val vOffset = vBuffer.position()
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride
        val cropWidth = crop.width()
        val cropHeight = crop.height()

        for (dy in contentRows) {
            val oy = sourceYForOutput[dy]
            for (dx in contentColumns) {
                val ox = sourceXForOutput[dx]
                val sourceX: Int
                val sourceY: Int
                when (rotation) {
                    90 -> {
                        sourceX = crop.left + oy
                        sourceY = crop.top + cropHeight - 1 - ox
                    }
                    180 -> {
                        sourceX = crop.left + cropWidth - 1 - ox
                        sourceY = crop.top + cropHeight - 1 - oy
                    }
                    270 -> {
                        sourceX = crop.left + cropWidth - 1 - oy
                        sourceY = crop.top + ox
                    }
                    else -> {
                        sourceX = crop.left + ox
                        sourceY = crop.top + oy
                    }
                }
                val yy = yBuffer.get(yOffset + sourceY * yRowStride + sourceX * yPixelStride).toInt() and 0xff
                val uIndex = uOffset + (sourceY / 2) * uRowStride + (sourceX / 2) * uPixelStride
                val vIndex = vOffset + (sourceY / 2) * vRowStride + (sourceX / 2) * vPixelStride
                val y = max(0, yy - 16)
                val u = (uBuffer.get(uIndex).toInt() and 0xff) - 128
                val v = (vBuffer.get(vIndex).toInt() and 0xff) - 128
                val red = ((298 * y + 409 * v + 128) shr 8).coerceIn(0, 255)
                val green = ((298 * y - 100 * u - 208 * v + 128) shr 8).coerceIn(0, 255)
                val blue = ((298 * y + 516 * u + 128) shr 8).coerceIn(0, 255)
                val pixel = dy * inputSize + dx
                inputValues[pixel] = normalizedRgb[red]
                inputValues[channelSize + pixel] = normalizedRgb[green]
                inputValues[2 * channelSize + pixel] = normalizedRgb[blue]
            }
        }
    }

    override fun close() {
        try {
            inputTensor.close()
        } finally {
            try {
                session.close()
            } finally {
                sessionOptions.close()
            }
        }
    }
}
