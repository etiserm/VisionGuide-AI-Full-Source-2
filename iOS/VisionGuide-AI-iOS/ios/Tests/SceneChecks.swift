import CoreGraphics
import Foundation

@main
struct SceneChecks {
    static func main() {
        let left = CGRect(x: 0.1, y: 0.2, width: 0.2, height: 0.5)
        let right = left.offsetBy(dx: 0.6, dy: 0)
        func object(_ name: String, _ box: CGRect = left, _ confidence: Float = 0.8) -> ObjectDetection {
            ObjectDetection(label: name, confidence: confidence, boundingBox: box, distanceSteps: 3...6)
        }
        let person = object("person")
        let pair = [person, object("person", left.offsetBy(dx: 0.06, dy: 0))]
        precondition(person.zone == "left" && object("person", right).zone == "right")
        let scene = pair + [object("car"), object("chair"), object("book"), object("bus", right, 0.39)]
        let selected = SceneDescription.dominantObjects(from: scene)
        precondition(selected.first?.label == "car" && !selected.contains { $0.label == "bus" })
        precondition(Set(selected.map(\.id)).count == 3 && selected.count == 4)
        precondition(SceneDescription.make(from: selected).contains("2 people"))
        precondition(SceneDescription.make(from: pair, includeDistance: true) == "2 people on the left.")
        precondition(SceneDescription.make(from: [person], includeDistance: true).contains("3 to 6 steps"))
        precondition(!SceneDescription.make(from: [person]).contains("steps"))
        precondition(SceneDescription.make(from: []).contains("can't clearly identify"))
        let cat = object("cat", left, 0.33)
        precondition(SceneDescription.make(from: [object("bus", right, 0.26), cat], includeDistance: true)
                     == "Possibly a cat on the left.")
        precondition(SceneDescription.make(from: [cat, person]) == "A person on the left.")
        let dog = object("dog", left.insetBy(dx: -0.02, dy: 0))
        let distinct = [dog, object("cat", right), person, object("wheelchair")]
        let resolved = RecognitionFilter.resolve([cat] + distinct)
        precondition(resolved.count == distinct.count && distinct.allSatisfy(resolved.contains))
        func steps(_ box: CGRect, _ fov: CGFloat? = 60, _ score: Float = 0.8) -> ClosedRange<Int>? {
            DistanceEstimator.estimateSteps(for: "person", boundingBox: box, frameHeightPixels: 640,
                                             horizontalFieldOfViewDegrees: fov, confidence: score)
        }
        precondition(steps(left) != nil && steps(left, nil) == nil)
        precondition(steps(left, 60, 0.44) == nil && steps(left, 60, .nan) == nil)
        precondition(steps(left.offsetBy(dx: -0.1, dy: 0)) == nil)
        precondition(steps(left.offsetBy(dx: 0, dy: -0.2)) == nil)
        precondition(steps(CGRect(x: 0.1, y: 0.1, width: 0.2, height: 0.01)) == nil)
        print("PASS. Scene grouping, priority, overlap filtering, speech and distance checks.")
    }
}
