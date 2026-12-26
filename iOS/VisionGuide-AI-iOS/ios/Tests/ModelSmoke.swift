import CoreImage
import CoreML
import Foundation

// Compare the application's Vision results with an independent, direct Core ML
// prediction for the same 640×480 camera frame, rotated right and letterboxed.
@main
struct ModelSmoke {
    static func buffer(width: Int, height: Int) -> CVPixelBuffer {
        var result: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, nil, &result
        )
        precondition(status == kCVReturnSuccess)
        return result!
    }

    static func main() throws {
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        guard let image = CIImage(contentsOf: url)?.oriented(.left) else {
            fatalError("Cannot read the image.")
        }
        let camera = buffer(width: 640, height: 480)
        let context = CIContext()
        let scale = CGAffineTransform(scaleX: 640 / image.extent.width, y: 480 / image.extent.height)
        context.render(image.transformed(by: scale), to: camera)

        let processor = try FrameProcessor()
        let detections = try processor.process(camera, horizontalFieldOfViewDegrees: 60)
        let unit = CGRect(x: 0, y: 0, width: 1, height: 1)
        precondition(!detections.isEmpty, "The fixture must contain a detectable object.")
        for object in detections {
            precondition(!object.boundingBox.isEmpty && unit.contains(object.boundingBox))
            precondition(Float(object.label) == nil, "Padded class IDs must never be spoken.")
            precondition((0...1).contains(object.confidence))
            precondition(object.confidence >= 0.45 || object.distanceSteps == nil)
        }

        let modelURL = Bundle.main.url(forResource: "VisionGuide", withExtension: "mlmodelc")!
        let model = try MLModel(contentsOf: modelURL)
        let square = buffer(width: 640, height: 640)
        let upright = CIImage(cvPixelBuffer: camera).oriented(.right)
            .transformed(by: CGAffineTransform(translationX: 80, y: 0))
        context.render(upright.composited(over: CIImage(color: .black)), to: square)
        let inputs = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: square)])
        let prediction = try model.prediction(from: inputs)
        let scores = prediction.featureValue(for: "confidence")!.multiArrayValue!
        let labels = model.modelDescription.classLabels as! [String]
        var peaks: [String: Float] = [:]
        for row in 0..<scores.shape[0].intValue {
            let values = labels.indices.map { scores[[NSNumber(value: row), NSNumber(value: $0)]].floatValue }
            let top = values.indices.max { values[$0] < values[$1] }!
            let label = labels[top]
            peaks[label] = max(peaks[label] ?? 0, values[top])
        }
        // Fixed tolerance allows small numerical differences between compute backends.
        for (label, objects) in Dictionary(grouping: detections, by: \.label) {
            let peak = objects.map(\.confidence).max()!
            guard let raw = peaks[label], abs(raw - peak) < 0.02 else {
                fatalError("Vision and Core ML scores differ for \(label): \(peak) versus \(String(describing: peaks[label])).")
            }
        }
        // The reused Vision request must not carry a previous scene across frames.
        let blank = buffer(width: 640, height: 480)
        context.render(CIImage(color: .black), to: blank)
        let emptyView = try processor.process(blank)
        precondition(emptyView.isEmpty, "Blank frame still reports objects.")
        print("PASS. \(detections.count) detections, \(detections.filter { $0.confidence >= 0.25 }.count) at threshold 0.25.")
    }
}
