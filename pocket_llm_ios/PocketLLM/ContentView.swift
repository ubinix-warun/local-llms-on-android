import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var viewModel: ChatViewModel

    var body: some View {
        VStack(spacing: 0) {
            header
            statusBar
            if viewModel.isReady {
                chatList
                composer
            } else {
                setupPanel
            }
        }
        .background(PocketTheme.background.ignoresSafeArea())
        .onAppear {
            viewModel.runAutoDemoIfRequested()
        }
    }

    private var header: some View {
        VStack(spacing: 2) {
            Text("Pocket LLM")
                .font(.system(size: 18, weight: .bold))
                .foregroundStyle(PocketTheme.assistantText)
            Text("On-device chat · iOS")
                .font(.system(size: 12))
                .foregroundStyle(PocketTheme.statusText)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
        .background(PocketTheme.surface)
    }

    private var statusBar: some View {
        HStack {
            Circle()
                .fill(viewModel.isReady ? PocketTheme.ready : PocketTheme.loading)
                .frame(width: 8, height: 8)
            Text(viewModel.status)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(PocketTheme.statusText)
                .accessibilityIdentifier("statusLabel")
            Spacer()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(PocketTheme.surface.opacity(0.9))
    }

    private var setupPanel: some View {
        VStack(spacing: 16) {
            Spacer()
            Text("Local chat stays on this iPhone.")
                .font(.title3.weight(.semibold))
                .foregroundStyle(PocketTheme.assistantText)
                .multilineTextAlignment(.center)
            Text("This demo runs the downloaded Qwen2.5 0.5B ONNX export on the iOS Simulator.")
                .font(.subheadline)
                .foregroundStyle(PocketTheme.statusText)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 28)

            if viewModel.isLoadingModel {
                ProgressView()
                    .tint(PocketTheme.sendFill)
            } else if !viewModel.isReady {
                Text("Model files are not in the simulator yet.")
                    .font(.footnote)
                    .foregroundStyle(PocketTheme.statusText)
            }

            if let error = viewModel.errorMessage {
                Text(error)
                    .font(.footnote)
                    .foregroundStyle(PocketTheme.loading)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 24)
                    .accessibilityIdentifier("errorLabel")
            }
            Spacer()
        }
    }

    private var chatList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(viewModel.messages) { message in
                        bubble(for: message)
                            .id(message.id)
                    }
                }
                .padding(16)
            }
            .onChange(of: viewModel.messages) { _, _ in
                if let last = viewModel.messages.last {
                    proxy.scrollTo(last.id, anchor: .bottom)
                }
            }
        }
    }

    private func bubble(for message: ChatMessage) -> some View {
        let isUser = message.role == "user"
        return HStack {
            if isUser { Spacer(minLength: 48) }
            Text(message.text.isEmpty && !isUser ? "…" : message.text)
                .font(.system(size: 16))
                .foregroundStyle(isUser ? PocketTheme.userText : PocketTheme.assistantText)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(isUser ? PocketTheme.userBubble : PocketTheme.assistantBubble)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .accessibilityIdentifier(isUser ? "userMessage" : "assistantMessage")
            if !isUser { Spacer(minLength: 48) }
        }
    }

    private var composer: some View {
        HStack(spacing: 10) {
            TextField("Type your message", text: $viewModel.draft, axis: .vertical)
                .textFieldStyle(.plain)
                .foregroundStyle(PocketTheme.inputText)
                .padding(12)
                .background(PocketTheme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .accessibilityIdentifier("promptField")
                .disabled(viewModel.isGenerating)

            Button(action: {
                if viewModel.isGenerating {
                    viewModel.stop()
                } else {
                    viewModel.sendDraft()
                }
            }) {
                Text(viewModel.isGenerating ? "Stop" : "Send")
                    .font(.headline)
                    .foregroundStyle(Color.black)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .background(viewModel.isGenerating ? PocketTheme.loading : PocketTheme.sendFill)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
            .accessibilityIdentifier("sendButton")
            .disabled(!viewModel.isGenerating && viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .padding(12)
        .background(PocketTheme.background)
    }
}
