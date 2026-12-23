import Foundation
import SwiftUI

struct ChatMessage: Identifiable, Equatable {
    let id = UUID()
    let role: String
    var text: String
}

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = []
    @Published var draft = ""
    @Published var status = "Model not installed"
    @Published var isLoadingModel = false
    @Published var isReady = false
    @Published var isGenerating = false
    @Published var errorMessage: String?

    private let engine = OnnxEngine()

    init() {
        if PocketModel.isInstalled {
            status = "Loading \(PocketModel.displayName)"
            Task { await loadInstalledModel() }
        } else {
            status = "Copy \(PocketModel.displayName) into the simulator"
        }
    }

    func sendDraft() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, isReady, !isGenerating else { return }
        draft = ""
        send(text)
    }

    func send(_ text: String) {
        guard isReady, !isGenerating else { return }
        messages.append(ChatMessage(role: "user", text: text))
        messages.append(ChatMessage(role: "assistant", text: ""))
        isGenerating = true
        status = "Generating"

        let history = messages.dropLast().map { (role: $0.role, text: $0.text) }
        let prompt = buildQwenPrompt(messages: Array(history), systemPrompt: PocketModel.systemPrompt)

        Task {
            do {
                let stream = await engine.generate(prompt: prompt)
                for try await piece in stream {
                    if let index = messages.indices.last {
                        messages[index].text += piece
                    }
                }
                if messages.last?.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == true {
                    messages[messages.count - 1].text = "(No reply)"
                }
                status = "Ready · \(PocketModel.displayName)"
                writeDemoResultIfNeeded()
            } catch {
                fail(error.localizedDescription)
            }
            isGenerating = false
        }
    }

    func stop() {
        Task { await engine.cancel() }
        isGenerating = false
        status = isReady ? "Ready · \(PocketModel.displayName)" : status
    }

    func runAutoDemoIfRequested() {
        let args = ProcessInfo.processInfo.arguments
        guard let index = args.firstIndex(of: "-autoDemo"), args.indices.contains(index + 1) else { return }
        let prompt = args[index + 1]
        Task {
            while !isReady && errorMessage == nil {
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
            guard isReady else { return }
            send(prompt)
        }
    }

    private func loadInstalledModel() async {
        isLoadingModel = true
        status = "Loading \(PocketModel.displayName)"
        do {
            try await engine.load(modelDirectory: PocketModel.directoryURL)
            isReady = true
            status = "Ready · \(PocketModel.displayName)"
        } catch {
            isReady = false
            fail(error.localizedDescription)
        }
        isLoadingModel = false
    }

    private func writeDemoResultIfNeeded() {
        guard ProcessInfo.processInfo.arguments.contains("-autoDemo") else { return }
        let reply = messages.last(where: { $0.role == "assistant" })?.text ?? ""
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("demo_result.txt")
        try? reply.write(to: url, atomically: true, encoding: .utf8)
        NSLog("POCKET_LLM_DEMO_RESULT: %@", reply)
    }

    private func fail(_ message: String) {
        errorMessage = message
        status = message
        isLoadingModel = false
        isGenerating = false
    }
}
