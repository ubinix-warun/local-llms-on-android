#import "OrtBridge.h"
#import <onnxruntime/onnxruntime_c_api.h>

#include <atomic>
#include <string>
#include <vector>

static NSString *const OrtBridgeErrorDomain = @"OrtBridge";

static NSError *OrtError(NSString *message) {
    return [NSError errorWithDomain:OrtBridgeErrorDomain
                               code:1
                           userInfo:@{NSLocalizedDescriptionKey: message}];
}

@implementation OrtBridge {
    const OrtApi *_api;
    OrtEnv *_env;
    OrtSessionOptions *_options;
    OrtSession *_session;
    OrtMemoryInfo *_memoryInfo;
    std::atomic<bool> _cancelled;
    ONNXTensorElementDataType _kvType;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        _cancelled = false;
        _kvType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    return self;
}

- (void)dealloc {
    [self unload];
}

- (BOOL)check:(OrtStatus *)status error:(NSError **)error context:(NSString *)context {
    if (status == nullptr) {
        return YES;
    }
    const char *message = _api->GetErrorMessage(status);
    NSString *text = [NSString stringWithFormat:@"%@: %s", context, message ? message : "unknown"];
    _api->ReleaseStatus(status);
    if (error) {
        *error = OrtError(text);
    }
    return NO;
}

- (void)unload {
    if (_session) {
        _api->ReleaseSession(_session);
        _session = nullptr;
    }
    if (_options) {
        _api->ReleaseSessionOptions(_options);
        _options = nullptr;
    }
    if (_memoryInfo) {
        _api->ReleaseMemoryInfo(_memoryInfo);
        _memoryInfo = nullptr;
    }
    if (_env) {
        _api->ReleaseEnv(_env);
        _env = nullptr;
    }
}

- (BOOL)loadModelAtPath:(NSString *)path error:(NSError **)error {
    [self unload];
    _cancelled = false;

    if (![self check:_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "pocket-llm", &_env) error:error context:@"CreateEnv"]) {
        return NO;
    }
    if (![self check:_api->CreateSessionOptions(&_options) error:error context:@"CreateSessionOptions"]) {
        return NO;
    }
    if (![self check:_api->SetIntraOpNumThreads(_options, 2) error:error context:@"SetIntraOpNumThreads"]) {
        return NO;
    }
    if (![self check:_api->SetSessionGraphOptimizationLevel(_options, ORT_ENABLE_BASIC) error:error context:@"SetSessionGraphOptimizationLevel"]) {
        return NO;
    }
    if (![self check:_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &_memoryInfo) error:error context:@"CreateCpuMemoryInfo"]) {
        return NO;
    }
    if (![self check:_api->CreateSession(_env, path.fileSystemRepresentation, _options, &_session) error:error context:@"CreateSession"]) {
        return NO;
    }

    OrtAllocator *allocator = nullptr;
    if (![self check:_api->GetAllocatorWithDefaultOptions(&allocator) error:error context:@"GetAllocator"]) {
        return NO;
    }

    size_t inputCount = 0;
    if (![self check:_api->SessionGetInputCount(_session, &inputCount) error:error context:@"SessionGetInputCount"]) {
        return NO;
    }
    for (size_t i = 0; i < inputCount; i++) {
        char *name = nullptr;
        if (![self check:_api->SessionGetInputName(_session, i, allocator, &name) error:error context:@"SessionGetInputName"]) {
            return NO;
        }
        std::string inputName(name ? name : "");
        allocator->Free(allocator, name);
        if (inputName == "past_key_values.0.key") {
            OrtTypeInfo *typeInfo = nullptr;
            if (![self check:_api->SessionGetInputTypeInfo(_session, i, &typeInfo) error:error context:@"SessionGetInputTypeInfo"]) {
                return NO;
            }
            const OrtTensorTypeAndShapeInfo *tensorInfo = nullptr;
            if (![self check:_api->CastTypeInfoToTensorInfo(typeInfo, &tensorInfo) error:error context:@"CastTypeInfoToTensorInfo"]) {
                _api->ReleaseTypeInfo(typeInfo);
                return NO;
            }
            if (![self check:_api->GetTensorElementType(tensorInfo, &_kvType) error:error context:@"GetTensorElementType"]) {
                _api->ReleaseTypeInfo(typeInfo);
                return NO;
            }
            _api->ReleaseTypeInfo(typeInfo);
        }
    }
    return YES;
}

- (OrtValue *)tensorWithData:(void *)data
                      length:(size_t)length
                       shape:(const int64_t *)shape
                   shapeCount:(size_t)shapeCount
                        type:(ONNXTensorElementDataType)type
                       error:(NSError **)error {
    OrtValue *value = nullptr;
    OrtStatus *status = _api->CreateTensorWithDataAsOrtValue(
        _memoryInfo, data, length, shape, shapeCount, type, &value);
    if (![self check:status error:error context:@"CreateTensor"]) {
        return nullptr;
    }
    return value;
}

- (BOOL)generateWithPromptIds:(NSArray<NSNumber *> *)promptIds
                    maxTokens:(NSInteger)maxTokens
                      handler:(OrtTokenHandler)handler
                        error:(NSError **)error {
    if (!_session) {
        if (error) {
            *error = OrtError(@"The ONNX model is not loaded.");
        }
        return NO;
    }
    _cancelled = false;

    const int layerCount = 24;
    const int kvHeads = 2;
    const int headDim = 64;
    const size_t kvElementSize = (_kvType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? 2 : 4;

    std::vector<std::string> pastNames;
    std::vector<OrtValue *> pastValues(layerCount * 2, nullptr);
    std::vector<std::vector<uint8_t>> emptyBuffers(layerCount * 2);
    int64_t emptyShape[] = {1, kvHeads, 0, headDim};

    for (int layer = 0; layer < layerCount; layer++) {
        for (int kv = 0; kv < 2; kv++) {
            int index = layer * 2 + kv;
            pastNames.push_back(std::string("past_key_values.") + std::to_string(layer) + (kv == 0 ? ".key" : ".value"));
            emptyBuffers[index].assign(kvElementSize, 0);
            pastValues[index] = [self tensorWithData:emptyBuffers[index].data()
                                              length:0
                                               shape:emptyShape
                                          shapeCount:4
                                                type:_kvType
                                               error:error];
            if (!pastValues[index]) {
                for (OrtValue *value : pastValues) {
                    if (value) _api->ReleaseValue(value);
                }
                return NO;
            }
        }
    }

    std::vector<int64_t> prompt;
    prompt.reserve(promptIds.count);
    for (NSNumber *number in promptIds) {
        prompt.push_back(number.longLongValue);
    }

    int64_t totalPosition = (int64_t)prompt.size();
    int64_t lastToken = 0;
    BOOL ok = YES;

    size_t outputCount = 0;
    if (![self check:_api->SessionGetOutputCount(_session, &outputCount) error:error context:@"SessionGetOutputCount"]) {
        ok = NO;
    }

    OrtAllocator *allocator = nullptr;
    if (ok && ![self check:_api->GetAllocatorWithDefaultOptions(&allocator) error:error context:@"GetAllocator"]) {
        ok = NO;
    }

    std::vector<std::string> outputNames;
    if (ok) {
        for (size_t i = 0; i < outputCount; i++) {
            char *name = nullptr;
            if (![self check:_api->SessionGetOutputName(_session, i, allocator, &name) error:error context:@"SessionGetOutputName"]) {
                ok = NO;
                break;
            }
            outputNames.emplace_back(name ? name : "");
            allocator->Free(allocator, name);
        }
    }

    for (NSInteger step = 0; ok && step < maxTokens; step++) {
        if (_cancelled) {
            break;
        }

        std::vector<int64_t> current = (step == 0) ? prompt : std::vector<int64_t>{lastToken};
        int64_t seqLen = (int64_t)current.size();
        std::vector<int64_t> attention((size_t)totalPosition, 1);
        std::vector<int64_t> positions((size_t)seqLen);
        int64_t startPos = totalPosition - seqLen;
        for (int64_t i = 0; i < seqLen; i++) {
            positions[(size_t)i] = startPos + i;
        }

        int64_t inputShape[] = {1, seqLen};
        int64_t maskShape[] = {1, totalPosition};
        OrtValue *inputIds = [self tensorWithData:current.data()
                                          length:current.size() * sizeof(int64_t)
                                           shape:inputShape
                                      shapeCount:2
                                            type:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                                           error:error];
        OrtValue *attentionMask = [self tensorWithData:attention.data()
                                               length:attention.size() * sizeof(int64_t)
                                                shape:maskShape
                                           shapeCount:2
                                                 type:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                                                error:error];
        OrtValue *positionIds = [self tensorWithData:positions.data()
                                             length:positions.size() * sizeof(int64_t)
                                              shape:inputShape
                                         shapeCount:2
                                               type:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                                              error:error];
        if (!inputIds || !attentionMask || !positionIds) {
            if (inputIds) _api->ReleaseValue(inputIds);
            if (attentionMask) _api->ReleaseValue(attentionMask);
            if (positionIds) _api->ReleaseValue(positionIds);
            ok = NO;
            break;
        }

        std::vector<const char *> inputNamePtrs;
        std::vector<const OrtValue *> inputValues;
        inputNamePtrs.push_back("input_ids");
        inputValues.push_back(inputIds);
        inputNamePtrs.push_back("attention_mask");
        inputValues.push_back(attentionMask);
        inputNamePtrs.push_back("position_ids");
        inputValues.push_back(positionIds);
        for (size_t i = 0; i < pastNames.size(); i++) {
            inputNamePtrs.push_back(pastNames[i].c_str());
            inputValues.push_back(pastValues[i]);
        }

        std::vector<const char *> outputNamePtrs;
        for (const auto &name : outputNames) {
            outputNamePtrs.push_back(name.c_str());
        }
        std::vector<OrtValue *> outputs(outputCount, nullptr);

        OrtStatus *runStatus = _api->Run(
            _session,
            nullptr,
            inputNamePtrs.data(),
            inputValues.data(),
            inputNamePtrs.size(),
            outputNamePtrs.data(),
            outputNamePtrs.size(),
            outputs.data());

        _api->ReleaseValue(inputIds);
        _api->ReleaseValue(attentionMask);
        _api->ReleaseValue(positionIds);

        if (![self check:runStatus error:error context:@"Run"]) {
            for (OrtValue *value : outputs) {
                if (value) _api->ReleaseValue(value);
            }
            ok = NO;
            break;
        }

        OrtValue *logitsValue = outputs[0];
        OrtTensorTypeAndShapeInfo *logitsInfo = nullptr;
        float *logits = nullptr;
        size_t dimCount = 0;
        if (![self check:_api->GetTensorTypeAndShape(logitsValue, &logitsInfo) error:error context:@"GetTensorTypeAndShape"] ||
            ![self check:_api->GetDimensionsCount(logitsInfo, &dimCount) error:error context:@"GetDimensionsCount"]) {
            if (logitsInfo) _api->ReleaseTensorTypeAndShapeInfo(logitsInfo);
            for (OrtValue *value : outputs) {
                if (value) _api->ReleaseValue(value);
            }
            ok = NO;
            break;
        }
        std::vector<int64_t> dims(dimCount);
        if (![self check:_api->GetDimensions(logitsInfo, dims.data(), dimCount) error:error context:@"GetDimensions"] ||
            ![self check:_api->GetTensorMutableData(logitsValue, (void **)&logits) error:error context:@"GetTensorMutableData"]) {
            _api->ReleaseTensorTypeAndShapeInfo(logitsInfo);
            for (OrtValue *value : outputs) {
                if (value) _api->ReleaseValue(value);
            }
            ok = NO;
            break;
        }
        _api->ReleaseTensorTypeAndShapeInfo(logitsInfo);

        int64_t vocab = dims.back();
        int64_t rows = dims.size() >= 2 ? dims[dims.size() - 2] : 1;
        float *lastLogits = logits + (rows - 1) * vocab;
        int32_t bestId = 0;
        float bestScore = lastLogits[0];
        for (int64_t i = 1; i < vocab; i++) {
            if (lastLogits[i] > bestScore) {
                bestScore = lastLogits[i];
                bestId = (int32_t)i;
            }
        }

        for (size_t i = 0; i < pastValues.size(); i++) {
            if (pastValues[i]) {
                _api->ReleaseValue(pastValues[i]);
                pastValues[i] = nullptr;
            }
        }
        for (size_t i = 1; i < outputs.size(); i++) {
            const std::string &name = outputNames[i];
            if (name.rfind("present.", 0) != 0) {
                continue;
            }
            // present.{layer}.{key|value} maps onto past_key_values.{layer}.{key|value}
            std::string pastName = "past_key_values." + name.substr(std::string("present.").size());
            for (size_t p = 0; p < pastNames.size(); p++) {
                if (pastNames[p] == pastName) {
                    pastValues[p] = outputs[i];
                    outputs[i] = nullptr;
                    break;
                }
            }
        }
        for (OrtValue *value : outputs) {
            if (value) _api->ReleaseValue(value);
        }

        BOOL stop = NO;
        handler(bestId, &stop);
        if (stop || bestId == 151643 || bestId == 151645) {
            break;
        }
        lastToken = bestId;
        totalPosition += 1;
    }

    for (OrtValue *value : pastValues) {
        if (value) _api->ReleaseValue(value);
    }
    return ok;
}

- (void)cancel {
    _cancelled = true;
}

@end
