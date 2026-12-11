import Foundation
import Vision

let args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty {
    fputs("Usage: vision_ocr <image_path> [...]\n", stderr)
    exit(1)
}

struct PageOCR: Encodable {
    let image_path: String
    let text: String
}

var results: [PageOCR] = []

for path in args {
    let url = URL(fileURLWithPath: path)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true

    let handler = VNImageRequestHandler(url: url, options: [:])
    var lines: [String] = []
    do {
        try handler.perform([request])
        for obs in request.results ?? [] {
            if let top = obs.topCandidates(1).first {
                lines.append(top.string)
            }
        }
    } catch {
        fputs("OCR error for \(path): \(error)\n", stderr)
    }
    results.append(PageOCR(image_path: path, text: lines.joined(separator: "\n")))
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted]
if let data = try? encoder.encode(results),
   let json = String(data: data, encoding: .utf8) {
    print(json)
}
