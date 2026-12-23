import Foundation

enum PocketModel {
    static let directoryName = "qwen2.5-0.5B-onnx"
    static let displayName = "Qwen2.5 0.5B ONNX"
    static let systemPrompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    static let requiredFiles = ["model.onnx", "model.onnx_data", "tokenizer.json"]

    static var modelsDirectory: URL {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return documents.appendingPathComponent("models", isDirectory: true)
    }

    static var directoryURL: URL {
        modelsDirectory.appendingPathComponent(directoryName, isDirectory: true)
    }

    static var isInstalled: Bool {
        requiredFiles.allSatisfy {
            FileManager.default.fileExists(atPath: directoryURL.appendingPathComponent($0).path)
        }
    }
}
