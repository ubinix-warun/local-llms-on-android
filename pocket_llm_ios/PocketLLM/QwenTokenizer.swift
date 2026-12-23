import Foundation

enum QwenTokenizerError: LocalizedError {
    case missingFile
    case invalidTokenizer
    case unknownToken(String)

    var errorDescription: String? {
        switch self {
        case .missingFile:
            return "tokenizer.json was not found next to the ONNX model."
        case .invalidTokenizer:
            return "tokenizer.json could not be read."
        case .unknownToken(let token):
            return "Tokenizer is missing token \(token)."
        }
    }
}

final class QwenTokenizer {
    private let vocab: [String: Int]
    private let idToToken: [Int: String]
    private let ranks: [String: Int]
    private let specialTokens: [String: Int]
    private let specialById: [Int: String]
    private let specialPattern: NSRegularExpression
    private let splitPattern: NSRegularExpression
    private let byteToUnicode: [UInt8: Character]
    private let unicodeToByte: [Character: UInt8]
    private var bpeCache: [String: [String]] = [:]

    init(tokenizerURL: URL) throws {
        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw QwenTokenizerError.missingFile
        }
        let data = try Data(contentsOf: tokenizerURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocabObject = model["vocab"] as? [String: Any] else {
            throw QwenTokenizerError.invalidTokenizer
        }

        var vocab: [String: Int] = [:]
        vocab.reserveCapacity(vocabObject.count)
        for (token, value) in vocabObject {
            if let id = value as? Int {
                vocab[token] = id
            } else if let id = value as? NSNumber {
                vocab[token] = id.intValue
            }
        }
        self.vocab = vocab
        self.idToToken = Dictionary(uniqueKeysWithValues: vocab.map { ($0.value, $0.key) })

        var ranks: [String: Int] = [:]
        if let merges = model["merges"] as? [Any] {
            ranks.reserveCapacity(merges.count)
            for (index, entry) in merges.enumerated() {
                if let pair = entry as? [String], pair.count == 2 {
                    ranks[pair[0] + "\u{1f}" + pair[1]] = index
                } else if let text = entry as? String {
                    let parts = text.split(separator: " ", maxSplits: 1).map(String.init)
                    if parts.count == 2 {
                        ranks[parts[0] + "\u{1f}" + parts[1]] = index
                    }
                }
            }
        }
        self.ranks = ranks

        var specialTokens: [String: Int] = [:]
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                guard let content = item["content"] as? String else { continue }
                let id = (item["id"] as? Int) ?? (item["id"] as? NSNumber)?.intValue
                if let id {
                    specialTokens[content] = id
                }
            }
        }
        self.specialTokens = specialTokens
        self.specialById = Dictionary(uniqueKeysWithValues: specialTokens.map { ($0.value, $0.key) })

        let escaped = specialTokens.keys
            .sorted { $0.count > $1.count }
            .map { NSRegularExpression.escapedPattern(for: $0) }
        let specialSource = escaped.isEmpty ? "(?!)" : escaped.joined(separator: "|")
        self.specialPattern = try NSRegularExpression(pattern: specialSource)

        let splitSource = Self.splitRegex(from: root)
            ?? #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        self.splitPattern = try NSRegularExpression(pattern: splitSource)

        let maps = Self.byteMaps()
        self.byteToUnicode = maps.byteToUnicode
        self.unicodeToByte = maps.unicodeToByte
    }

    func encode(_ text: String) throws -> [Int] {
        let normalized = text.precomposedStringWithCanonicalMapping
        let nsText = normalized as NSString
        let full = NSRange(location: 0, length: nsText.length)
        let matches = specialPattern.matches(in: normalized, range: full)

        var ids: [Int] = []
        var cursor = 0
        for match in matches {
            if match.range.location > cursor {
                let piece = nsText.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
                ids.append(contentsOf: try encodeOrdinary(piece))
            }
            let special = nsText.substring(with: match.range)
            guard let id = specialTokens[special] else {
                throw QwenTokenizerError.unknownToken(special)
            }
            ids.append(id)
            cursor = match.range.location + match.range.length
        }
        if cursor < nsText.length {
            ids.append(contentsOf: try encodeOrdinary(nsText.substring(from: cursor)))
        }
        return ids
    }

    func decode(_ ids: [Int], skipSpecialTokens: Bool = true) -> String {
        var bytes = Data()
        var text = ""

        func flush() {
            if bytes.isEmpty { return }
            text += String(decoding: bytes, as: UTF8.self)
            bytes.removeAll(keepingCapacity: true)
        }

        for id in ids {
            if let special = specialById[id] {
                flush()
                if !skipSpecialTokens {
                    text += special
                }
                continue
            }
            guard let token = idToToken[id] else { continue }
            for character in token {
                if let byte = unicodeToByte[character] {
                    bytes.append(byte)
                }
            }
        }
        flush()
        return text
    }

    private func encodeOrdinary(_ text: String) throws -> [Int] {
        guard !text.isEmpty else { return [] }
        let nsText = text as NSString
        let matches = splitPattern.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        var ids: [Int] = []
        for match in matches {
            let piece = nsText.substring(with: match.range)
            let byteLevel = String(piece.utf8.map { byteToUnicode[$0] ?? "?" })
            for token in bpe(byteLevel) {
                guard let id = vocab[token] else {
                    throw QwenTokenizerError.unknownToken(token)
                }
                ids.append(id)
            }
        }
        return ids
    }

    private func bpe(_ token: String) -> [String] {
        if let cached = bpeCache[token] {
            return cached
        }
        var word = token.map(String.init)
        while word.count > 1 {
            var bestRank = Int.max
            var bestIndex = -1
            for index in 0..<(word.count - 1) {
                let key = word[index] + "\u{1f}" + word[index + 1]
                if let rank = ranks[key], rank < bestRank {
                    bestRank = rank
                    bestIndex = index
                }
            }
            if bestIndex < 0 { break }
            let left = word[bestIndex]
            let right = word[bestIndex + 1]
            let merged = left + right
            var next: [String] = []
            var index = 0
            while index < word.count {
                if index < word.count - 1 && word[index] == left && word[index + 1] == right {
                    next.append(merged)
                    index += 2
                } else {
                    next.append(word[index])
                    index += 1
                }
            }
            word = next
        }
        bpeCache[token] = word
        return word
    }

    private static func splitRegex(from root: [String: Any]) -> String? {
        guard let pre = root["pre_tokenizer"] as? [String: Any] else { return nil }
        let candidates: [[String: Any]]
        if let sequence = pre["pretokenizers"] as? [[String: Any]] {
            candidates = sequence
        } else {
            candidates = [pre]
        }
        for candidate in candidates where (candidate["type"] as? String) == "Split" {
            if let pattern = candidate["pattern"] as? [String: Any],
               let regex = pattern["Regex"] as? String,
               !regex.isEmpty {
                return regex
            }
        }
        return nil
    }

    private static func byteMaps() -> (byteToUnicode: [UInt8: Character], unicodeToByte: [Character: UInt8]) {
        var bytes: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars: [Int] = bytes
        var extra = 0
        for value in 0...255 where !bytes.contains(value) {
            bytes.append(value)
            scalars.append(256 + extra)
            extra += 1
        }
        var byteToUnicode: [UInt8: Character] = [:]
        var unicodeToByte: [Character: UInt8] = [:]
        for index in bytes.indices {
            let character = Character(UnicodeScalar(scalars[index])!)
            byteToUnicode[UInt8(bytes[index])] = character
            unicodeToByte[character] = UInt8(bytes[index])
        }
        return (byteToUnicode, unicodeToByte)
    }
}
