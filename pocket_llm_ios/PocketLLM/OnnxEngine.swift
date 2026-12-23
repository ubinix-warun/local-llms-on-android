import Foundation

enum OnnxEngineError: LocalizedError {
    case loadFailed(String)
    case tokenizerFailed(String)
    case generationFailed(String)

    var errorDescription: String? {
        switch self {
        case .loadFailed(let message), .tokenizerFailed(let message), .generationFailed(let message):
            return message
        }
    }
}

actor OnnxEngine {
    private let bridge = OrtBridge()
    private var tokenizer: QwenTokenizer?

    func load(modelDirectory: URL) throws {
        let modelURL = modelDirectory.appendingPathComponent("model.onnx")
        let tokenizerURL = modelDirectory.appendingPathComponent("tokenizer.json")
        do {
            tokenizer = try QwenTokenizer(tokenizerURL: tokenizerURL)
        } catch {
            throw OnnxEngineError.tokenizerFailed(error.localizedDescription)
        }
        do {
            try bridge.loadModel(atPath: modelURL.path)
        } catch {
            throw OnnxEngineError.loadFailed(error.localizedDescription)
        }
    }

    func generate(prompt: String, maxTokens: Int = 48) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    guard let tokenizer else {
                        throw OnnxEngineError.generationFailed("Tokenizer is not loaded.")
                    }
                    let promptIds = try tokenizer.encode(prompt).map { NSNumber(value: $0) }
                    var generated: [Int] = []
                    try bridge.generate(withPromptIds: promptIds, maxTokens: maxTokens) { tokenId, stop in
                        if tokenId == 151643 || tokenId == 151645 {
                            stop.pointee = true
                            return
                        }
                        generated.append(Int(tokenId))
                        let piece = tokenizer.decode([Int(tokenId)])
                        if !piece.isEmpty {
                            continuation.yield(piece)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    func cancel() {
        bridge.cancel()
    }
}

func buildQwenPrompt(messages: [(role: String, text: String)], systemPrompt: String) -> String {
    var prompt = "<|im_start|>system\n\(systemPrompt)<|im_end|>\n"
    for message in messages {
        prompt += "<|im_start|>\(message.role)\n\(message.text)<|im_end|>\n"
    }
    prompt += "<|im_start|>assistant\n"
    return prompt
}
