#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef void (^OrtTokenHandler)(int32_t tokenId, BOOL *stop);

@interface OrtBridge : NSObject

- (BOOL)loadModelAtPath:(NSString *)path error:(NSError * _Nullable * _Nullable)error;
- (BOOL)generateWithPromptIds:(NSArray<NSNumber *> *)promptIds
                    maxTokens:(NSInteger)maxTokens
                      handler:(OrtTokenHandler)handler
                        error:(NSError * _Nullable * _Nullable)error;
- (void)cancel;
- (void)unload;

@end

NS_ASSUME_NONNULL_END
