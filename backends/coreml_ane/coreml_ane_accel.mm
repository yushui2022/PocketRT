#include "../../core/internal/backend_iface.hpp"

#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <cstring>

namespace pocketrt {

// Fixed-Shape Apple Neural Engine (16-core ANE) Vision Encoder Offload Bridge
class CoreMLAneAccelerator final : public VisionAccelerator {
public:
    bool init(const char* mlmodelc_path) {
        if (!mlmodelc_path || mlmodelc_path[0] == '\0') return false;
        @autoreleasepool {
            NSString* ns_path = [NSString stringWithUTF8String:mlmodelc_path];
            if (![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) return false;
            NSURL* url = [NSURL fileURLWithPath:ns_path];
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            NSError* err = nil;
            model_ = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!model_) return false;

            NSDictionary<NSString*, MLFeatureDescription*>* inputs = model_.modelDescription.inputDescriptionsByName;
            NSDictionary<NSString*, MLFeatureDescription*>* outputs = model_.modelDescription.outputDescriptionsByName;
            in_name_  = inputs.allKeys.firstObject;
            out_name_ = outputs.allKeys.firstObject;
            return (in_name_ != nil && out_name_ != nil);
        }
    }

    prt_vision_accel_t type() const noexcept override { return PRT_VISION_ACCEL_COREML_ANE; }
    const char* name() const noexcept override { return "Apple-CoreML-16Core-ANE"; }
    bool is_available() const noexcept override { return model_ != nil; }

    bool encode_fixed_slice(
        const float* chw_rgb,
        uint32_t image_size,
        float* out_visual_embeds,
        uint32_t num_visual_tokens,
        uint32_t llm_hidden_dim
    ) override {
        if (!model_ || !chw_rgb || !out_visual_embeds) return false;
        @autoreleasepool {
            NSError* err = nil;
            NSArray<NSNumber*>* shape = @[@1, @3, @(image_size), @(image_size)];
            NSArray<NSNumber*>* strides = @[
                @(3 * image_size * image_size),
                @(image_size * image_size),
                @(image_size),
                @1
            ];
            MLMultiArray* arr = [[MLMultiArray alloc] initWithDataPointer:const_cast<float*>(chw_rgb)
                                                                    shape:shape
                                                                 dataType:MLMultiArrayDataTypeFloat32
                                                                  strides:strides
                                                              deallocator:nil
                                                                    error:&err];
            if (!arr) return false;

            NSDictionary<NSString*, id>* dict = @{in_name_: [MLFeatureValue featureValueWithMultiArray:arr]};
            MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
            if (!provider) return false;

            id<MLFeatureProvider> res = [model_ predictionFromFeatures:provider error:&err];
            if (!res) return false;
            MLMultiArray* out_arr = [res featureValueForName:out_name_].multiArrayValue;
            if (!out_arr) return false;

            const size_t expected = static_cast<size_t>(num_visual_tokens) * llm_hidden_dim;
            if (static_cast<size_t>(out_arr.count) < expected) return false;

            if (out_arr.dataType == MLMultiArrayDataTypeFloat32) {
                std::memcpy(out_visual_embeds, out_arr.dataPointer, expected * sizeof(float));
            } else if (out_arr.dataType == MLMultiArrayDataTypeFloat16) {
                const auto* hptr = static_cast<const uint16_t*>(out_arr.dataPointer);
                for (size_t i = 0; i < expected; ++i) out_visual_embeds[i] = fp16_to_fp32(hptr[i]);
            } else {
                return false;
            }
            return true;
        }
    }

private:
    MLModel* model_ = nil;
    NSString* in_name_ = nil;
    NSString* out_name_ = nil;
};

std::unique_ptr<VisionAccelerator> create_coreml_ane_accelerator(const char* mlmodelc_path) {
    auto acc = std::make_unique<CoreMLAneAccelerator>();
    if (!acc->init(mlmodelc_path)) return nullptr;
    return acc;
}

} // namespace pocketrt

#else

namespace pocketrt {
std::unique_ptr<VisionAccelerator> create_coreml_ane_accelerator(const char*) {
    return nullptr;
}
} // namespace pocketrt

#endif
