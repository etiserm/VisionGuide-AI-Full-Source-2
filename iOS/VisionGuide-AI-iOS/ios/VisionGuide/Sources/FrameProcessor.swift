import CoreML
import CoreVideo
import ImageIO
import Vision

enum FrameProcessorError: LocalizedError {
    case modelMissing
    case labelsMissing
    case labelsMismatch
    case invalidModelOutput

    var errorDescription: String? {
        switch self {
        case .modelMissing:
            return "The VisionGuide Core ML model is not included in this app yet."
        case .labelsMissing:
            return "The VisionGuide object labels are missing from this app."
        case .labelsMismatch:
            return "The object labels and recognition model do not match."
        case .invalidModelOutput:
            return "The VisionGuide model returned an unsupported result format."
        }
    }
}

final class FrameProcessor {
    private let request: VNCoreMLRequest
    private let labels: [String]
    private let supportedLabels: Set<String>
    private let inputSize: CGSize

    init(modelName: String = "VisionGuide") throws {
        guard let modelURL = Bundle.main.url(
            forResource: modelName,
            withExtension: "mlmodelc"
        ) else {
            throw FrameProcessorError.modelMissing
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)
        guard let labelsURL = Bundle.main.url(forResource: "VisionGuideClasses", withExtension: "json") else {
            throw FrameProcessorError.labelsMissing
        }
        labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: labelsURL))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
        supportedLabels = Set(labels)
        guard !labels.isEmpty, !supportedLabels.contains(""), supportedLabels.count == labels.count else {
            throw FrameProcessorError.labelsMismatch
        }
        // YOLO-World pads its 93 object names with numeric class IDs up to 160.
        if let modelLabels = model.modelDescription.classLabels as? [String],
           modelLabels.prefix(labels.count).map({ $0.lowercased() }) != labels {
            throw FrameProcessorError.labelsMismatch
        }
        guard let imageConstraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint,
              imageConstraint.pixelsWide > 0, imageConstraint.pixelsHigh > 0
        else {
            throw FrameProcessorError.invalidModelOutput
        }
        inputSize = CGSize(
            width: CGFloat(imageConstraint.pixelsWide),
            height: CGFloat(imageConstraint.pixelsHigh)
        )

        let visionModel = try VNCoreMLModel(for: model)
        request = VNCoreMLRequest(model: visionModel)
        request.imageCropAndScaleOption = .scaleFit
    }

    func process(
        _ pixelBuffer: CVPixelBuffer,
        horizontalFieldOfViewDegrees: CGFloat? = nil
    ) throws -> [ObjectDetection] {
        let handler = VNImageRequestHandler(
            cvPixelBuffer: pixelBuffer,
            orientation: .right,
            options: [:]
        )
        try handler.perform([request])
        let frameHeight = CGFloat(CVPixelBufferGetWidth(pixelBuffer))

        if let observations = request.results as? [VNRecognizedObjectObservation] {
            return observations.compactMap { observation in
                guard let label = observation.labels.first else { return nil }
                let normalizedLabel = label.identifier.lowercased()
                // Vision normalizes the label scores within each box. The model's
                // original class score is their product with the box confidence.
                let confidence = observation.confidence * label.confidence
                let rawBox = observation.boundingBox
                guard supportedLabels.contains(normalizedLabel), confidence > 0, confidence <= 1,
                      rawBox.origin.x.isFinite, rawBox.origin.y.isFinite,
                      rawBox.size.width.isFinite, rawBox.size.height.isFinite,
                      rawBox.size.width > 0, rawBox.size.height > 0 else { return nil }
                let box = rawBox.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
                guard !box.isEmpty else { return nil }
                return ObjectDetection(
                    label: normalizedLabel,
                    confidence: confidence,
                    boundingBox: box,
                    distanceSteps: DistanceEstimator.estimateSteps(
                        for: normalizedLabel,
                        boundingBox: box,
                        frameHeightPixels: frameHeight,
                        horizontalFieldOfViewDegrees: horizontalFieldOfViewDegrees,
                        confidence: confidence
                    )
                )
            }
        }

        guard let observations = request.results as? [VNCoreMLFeatureValueObservation] else {
            throw FrameProcessorError.invalidModelOutput
        }

        var outputs: [String: MLMultiArray] = [:]
        for observation in observations {
            if let array = observation.featureValue.multiArrayValue {
                outputs[observation.featureName] = array
            }
        }
        guard let confidence = outputs["confidence"],
              let coordinates = outputs["coordinates"],
              confidence.shape.count == 2,
              coordinates.shape.count == 2,
              coordinates.shape[1].intValue == 4,
              confidence.shape[0].intValue == coordinates.shape[0].intValue,
              confidence.shape[1].intValue >= labels.count
        else {
            throw FrameProcessorError.invalidModelOutput
        }

        let boxCount = confidence.shape[0].intValue
        let classCount = confidence.shape[1].intValue
        guard boxCount > 0 else { return [] }
        let contentRect = fittedImageRect(for: pixelBuffer)
        guard contentRect.width > 0, contentRect.height > 0 else { return [] }

        var detections: [ObjectDetection] = []
        // NMS can return a variable number of boxes. Avoid reserving the full upper bound
        // on every frame when only a few objects are normally visible.
        detections.reserveCapacity(min(boxCount, 32))

        for match in bestClasses(in: confidence, boxCount: boxCount, classCount: classCount) {
            guard labels.indices.contains(match.label) else { continue }
            let boxIndex = match.box
            let bestConfidence = match.score

            let centerX = CGFloat(coordinates[[NSNumber(value: boxIndex), NSNumber(value: 0)]].doubleValue)
            let centerY = CGFloat(coordinates[[NSNumber(value: boxIndex), NSNumber(value: 1)]].doubleValue)
            let width = CGFloat(coordinates[[NSNumber(value: boxIndex), NSNumber(value: 2)]].doubleValue)
            let height = CGFloat(coordinates[[NSNumber(value: boxIndex), NSNumber(value: 3)]].doubleValue)
            guard centerX.isFinite, centerY.isFinite, width.isFinite, height.isFinite,
                  width > 0, height > 0 else { continue }

            // The exported YOLO model returns normalized center-based boxes in its square input.
            // Vision's .scaleFit adds letterboxing, so map boxes back to the oriented camera frame.
            let mappedCenterX = (centerX * inputSize.width - contentRect.minX) / contentRect.width
            let mappedCenterY = (centerY * inputSize.height - contentRect.minY) / contentRect.height
            let mappedWidth = width * inputSize.width / contentRect.width
            let mappedHeight = height * inputSize.height / contentRect.height
            let minX = max(0, mappedCenterX - mappedWidth / 2)
            let maxX = min(1, mappedCenterX + mappedWidth / 2)
            let minTopY = max(0, mappedCenterY - mappedHeight / 2)
            let maxTopY = min(1, mappedCenterY + mappedHeight / 2)
            guard maxX > minX, maxTopY > minTopY else { continue }

            let label = labels[match.label]
            let box = CGRect(
                x: minX,
                y: 1 - maxTopY,
                width: maxX - minX,
                height: maxTopY - minTopY
            )
            detections.append(
                ObjectDetection(
                    label: label,
                    confidence: bestConfidence,
                    boundingBox: box,
                    distanceSteps: DistanceEstimator.estimateSteps(
                        for: label,
                        boundingBox: box,
                        frameHeightPixels: frameHeight,
                        horizontalFieldOfViewDegrees: horizontalFieldOfViewDegrees,
                        confidence: bestConfidence
                    )
                )
            )
        }

        return detections
    }

    private func bestClasses(
        in confidence: MLMultiArray,
        boxCount: Int,
        classCount: Int
    ) -> [(box: Int, label: Int, score: Float)] {
        func scan(_ scoreAt: (Int, Int) -> Float) -> [(box: Int, label: Int, score: Float)] {
            var matches: [(box: Int, label: Int, score: Float)] = []
            matches.reserveCapacity(min(boxCount, 32))
            for box in 0..<boxCount {
                var label = -1
                var bestScore: Float = 0
                for candidate in 0..<classCount {
                    let score = scoreAt(box, candidate)
                    if score > bestScore, score <= 1 {
                        bestScore = score
                        label = candidate
                    }
                }
                if label >= 0 { matches.append((box, label, bestScore)) }
            }
            return matches
        }

        if confidence.dataType == .float32 {
            let rowStride = confidence.strides[0].intValue
            let labelStride = confidence.strides[1].intValue
            let matches = confidence.withUnsafeBufferPointer(ofType: Float.self) { values in
                guard rowStride > 0, labelStride > 0,
                      (boxCount - 1) * rowStride + (classCount - 1) * labelStride < values.count
                else { return nil as [(box: Int, label: Int, score: Float)]? }
                return scan { row, label in values[row * rowStride + label * labelStride] }
            }
            if let matches { return matches }
        }

        return scan { row, label in
            confidence[[NSNumber(value: row), NSNumber(value: label)]].floatValue
        }
    }

    private func fittedImageRect(for pixelBuffer: CVPixelBuffer) -> CGRect {
        // .right rotates the landscape sensor buffer into portrait before Vision resizes it.
        let orientedSize = CGSize(
            width: CGFloat(CVPixelBufferGetHeight(pixelBuffer)),
            height: CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        )
        let scale = min(inputSize.width / orientedSize.width, inputSize.height / orientedSize.height)
        let width = orientedSize.width * scale
        let height = orientedSize.height * scale
        return CGRect(
            x: (inputSize.width - width) / 2,
            y: (inputSize.height - height) / 2,
            width: width,
            height: height
        )
    }
}
