// idol_ane_mps.mm — Portable zero-copy PyTorch MPS <-> CoreML ANE async offload bridge
// for suvadityamuk/idol-metal (macOS 14/15/26, Apple M1-M5, PyTorch 2.8-2.15).
//
// Supports exact Idol sequence lengths (L_cond=12,294 -> 64x193=12,352, L_uncond=8,195 -> 64x129=8,256)
// via zero-overhead hardware zero-padding inside the GPU LC<->NCHW transpose kernels.
// Zero CPU memcpy: 16 KB page-aligned SharedANETensor + MLPredictionOptions.outputBackings
// + FIFO MTLCommandQueue completion handler -> high-QoS ANE dispatch queue.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <string.h>

#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>

namespace {

static const char* kTransposePadShaderSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

// Transpose [L_real, C] -> [C, L_pad] (NCHW, N=1), zero-padding rows l >= L_real on the fly!
kernel void lc_to_nchw_pad_f16(
    device const half* src [[buffer(0)]],
    device half* dst       [[buffer(1)]],
    constant uint& C       [[buffer(2)]],
    constant uint& L_real  [[buffer(3)]],
    constant uint& L_pad   [[buffer(4)]],
    uint2 gid              [[thread_position_in_grid]]
) {
    uint l = gid.x;
    uint c = gid.y;
    if (l >= L_pad || c >= C) return;
    half v = (l < L_real) ? src[ulong(l) * C + c] : half(0.0h);
    dst[ulong(c) * L_pad + l] = v;
}

// Transpose [C, L_pad] (NCHW, N=1) -> [L_real, C], discarding padded rows l >= L_real!
kernel void nchw_to_lc_unpad_f16(
    device const half* src [[buffer(0)]],
    device half* dst       [[buffer(1)]],
    constant uint& C       [[buffer(2)]],
    constant uint& L_real  [[buffer(3)]],
    constant uint& L_pad   [[buffer(4)]],
    uint2 gid              [[thread_position_in_grid]]
) {
    uint l = gid.x;
    uint c = gid.y;
    if (l >= L_real || c >= C) return;
    dst[ulong(l) * C + c] = src[ulong(c) * L_pad + l];
}
)METAL";

static id<MTLComputePipelineState> gPsoLcToNchw = nil;
static id<MTLComputePipelineState> gPsoNchwToLc = nil;

static void ensurePipelines(id<MTLDevice> dev) {
    if (gPsoLcToNchw != nil && gPsoNchwToLc != nil) return;
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kTransposePadShaderSrc];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    TORCH_CHECK(lib != nil, "Metal shader compile failed: ",
                err ? [[err localizedDescription] UTF8String] : "unknown");
    gPsoLcToNchw = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lc_to_nchw_pad_f16"] error:&err];
    TORCH_CHECK(gPsoLcToNchw != nil, "lc_to_nchw_pad_f16 PSO failed");
    gPsoNchwToLc = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nchw_to_lc_unpad_f16"] error:&err];
    TORCH_CHECK(gPsoNchwToLc != nil, "nchw_to_lc_unpad_f16 PSO failed");
}

static inline id<MTLBuffer> getMTLBufferStorage(const at::Tensor& t) {
    return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}

static inline size_t getByteOffset(const at::Tensor& t) {
    return static_cast<size_t>(t.storage_offset()) * t.element_size();
}

struct SharedANETensorObj {
    int C, H, W;
    size_t count;
    size_t byteCount;
    void* rawPtr = nullptr;
    id<MTLBuffer> mtlBuf = nil;
    MLMultiArray* multiArray = nil;

    SharedANETensorObj(id<MTLDevice> dev, int c, int h, int w) : C(c), H(h), W(w) {
        count = static_cast<size_t>(c) * h * w;
        const size_t pageSize = 16384;
        size_t rawBytes = count * sizeof(uint16_t);
        byteCount = ((rawBytes + pageSize - 1) / pageSize) * pageSize;
        int rc = posix_memalign(&rawPtr, pageSize, byteCount);
        TORCH_CHECK(rc == 0 && rawPtr != nullptr, "posix_memalign failed");
        memset(rawPtr, 0, byteCount);

        mtlBuf = [dev newBufferWithBytesNoCopy:rawPtr
                                        length:byteCount
                                       options:MTLResourceStorageModeShared
                                   deallocator:nil];
        TORCH_CHECK(mtlBuf != nil, "newBufferWithBytesNoCopy failed");

        NSArray<NSNumber*>* shape = @[@1, @(c), @(h), @(w)];
        NSArray<NSNumber*>* strides = @[@(c * h * w), @(h * w), @(w), @1];
        NSError* err = nil;
        multiArray = [[MLMultiArray alloc] initWithDataPointer:rawPtr
                                                         shape:shape
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                       strides:strides
                                                   deallocator:nil
                                                         error:&err];
        TORCH_CHECK(multiArray != nil, "MLMultiArray init failed");
    }

    ~SharedANETensorObj() {
        multiArray = nil;
        mtlBuf = nil;
        if (rawPtr != nullptr) {
            free(rawPtr);
            rawPtr = nullptr;
        }
    }
};

class ANEOpRunner {
public:
    ANEOpRunner(const std::string& packagePath,
                int inC, int inH, int inW,
                int outC, int outH, int outW,
                const std::string& inputName = "x",
                const std::string& outputName = "y")
        : inC_(inC), inH_(inH), inW_(inW), outC_(outC), outH_(outH), outW_(outW) {
        TORCH_CHECK(inH * inW == outH * outW, "Input and output spatial lengths must match");
        @autoreleasepool {
            id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
            ensurePipelines(dev);

            NSURL* pkgURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:packagePath.c_str()]];
            NSError* err = nil;
            NSURL* compiledURL = pkgURL;
            if (![[pkgURL pathExtension] isEqualToString:@"mlmodelc"]) {
                compiledURL = [MLModel compileModelAtURL:pkgURL error:&err];
                TORCH_CHECK(compiledURL != nil, "MLModel compile failed: ",
                            err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsAll;
            model_ = [MLModel modelWithContentsOfURL:compiledURL configuration:cfg error:&err];
            TORCH_CHECK(model_ != nil, "MLModel load failed: ",
                        err ? [[err localizedDescription] UTF8String] : "unknown");

            inputName_ = [NSString stringWithUTF8String:inputName.c_str()];
            outputName_ = [NSString stringWithUTF8String:outputName.c_str()];
            inTensor_ = std::make_unique<SharedANETensorObj>(dev, inC, inH, inW);
            outTensor_ = std::make_unique<SharedANETensorObj>(dev, outC, outH, outW);

            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            aneQueue_ = dispatch_queue_create("idol.metal.ane.runner", attr);
            sem_ = dispatch_semaphore_create(0);
        }
    }

    ~ANEOpRunner() {
        if (inflight_) {
            dispatch_semaphore_wait(sem_, DISPATCH_TIME_FOREVER);
            inflight_ = false;
        }
        model_ = nil;
    }

    /// Launch ANE asynchronously from MPS tensor x_lc [L_real, inC] where L_real <= inH * inW.
    void launch_async(const at::Tensor& x_lc) {
        TORCH_CHECK(!inflight_, "ANEOpRunner already has an inflight call");
        TORCH_CHECK(x_lc.is_mps() && x_lc.is_contiguous() && x_lc.scalar_type() == at::kHalf,
                    "x_lc must be contiguous FP16 MPS tensor");
        const int L_pad = inH_ * inW_;
        const int L_real = static_cast<int>(x_lc.size(0));
        TORCH_CHECK(x_lc.dim() == 2 && L_real > 0 && L_real <= L_pad && x_lc.size(1) == inC_,
                    "Expected x_lc shape [L<= ", L_pad, ", ", inC_, "], got [", L_real, ", ", x_lc.size(1), "]");
        lastLReal_ = L_real;

        @autoreleasepool {
            at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
            id<MTLBuffer> srcBuf = getMTLBufferStorage(x_lc);
            size_t srcOffset = getByteOffset(x_lc);
            id<MTLBuffer> dstBuf = inTensor_->mtlBuf;
            uint32_t cU = static_cast<uint32_t>(inC_);
            uint32_t lrU = static_cast<uint32_t>(L_real);
            uint32_t lpU = static_cast<uint32_t>(L_pad);

            // Encode LC->NCHW directly onto PyTorch's own MPSStream compute encoder (100% FIFO ordered!)
            dispatch_sync(stream->queue(), ^{
                id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
                [enc setComputePipelineState:gPsoLcToNchw];
                [enc setBuffer:srcBuf offset:srcOffset atIndex:0];
                [enc setBuffer:dstBuf offset:0 atIndex:1];
                [enc setBytes:&cU length:4 atIndex:2];
                [enc setBytes:&lrU length:4 atIndex:3];
                [enc setBytes:&lpU length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((lpU + 15) / 16, (cU + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                stream->endKernelCoalescing();
            });

            inflight_ = true;
            lastError_.clear();

            MLModel* model = model_;
            NSString* inName = inputName_;
            NSString* outName = outputName_;
            MLMultiArray* inArr = inTensor_->multiArray;
            MLMultiArray* outArr = outTensor_->multiArray;
            void* outRaw = outTensor_->rawPtr;
            size_t outBytes = outTensor_->count * sizeof(uint16_t);
            dispatch_queue_t q = aneQueue_;
            dispatch_semaphore_t sem = sem_;
            double* aneMsPtr = &lastAneMs_;
            bool* zeroCopyPtr = &lastZeroCopy_;
            std::string* errPtr = &lastError_;

            // Attach completion handler to PyTorch's active CB and commit immediately so ANE starts
            // right after the transpose while PyTorch queues SDPA onto the next CB!
            stream->addCompletedHandler(^(id<MTLCommandBuffer>) {
                dispatch_async(q, ^{
                    @autoreleasepool {
                        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
                        NSError* err = nil;
                        MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:inArr];
                        MLDictionaryFeatureProvider* provider =
                            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{inName: fv} error:&err];
                        if (provider == nil) {
                            *errPtr = "provider init failed";
                            dispatch_semaphore_signal(sem);
                            return;
                        }
                        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
                        opts.outputBackings = @{outName: outArr};
                        id<MLFeatureProvider> res = [model predictionFromFeatures:provider options:opts error:&err];
                        if (res == nil) {
                            *errPtr = err ? [[err localizedDescription] UTF8String] : "ANE prediction failed";
                        } else {
                            MLMultiArray* resArr = [res featureValueForName:outName].multiArrayValue;
                            if (resArr != nil && resArr.dataPointer == outRaw) {
                                *zeroCopyPtr = true;
                            } else {
                                *zeroCopyPtr = false;
                                if (resArr != nil) memcpy(outRaw, resArr.dataPointer, outBytes);
                            }
                        }
                        *aneMsPtr = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
                        dispatch_semaphore_signal(sem);
                    }
                });
            });
            stream->synchronize(at::mps::SyncType::COMMIT);
        }
    }

    /// Wait for ANE completion (GIL released) and unpad-transpose [outC, L_pad] -> [L_real, outC] into MPS tensor.
    at::Tensor wait(c10::optional<at::Tensor> out_opt = c10::nullopt) {
        TORCH_CHECK(inflight_, "wait() called without launch_async()");
        {
            py::gil_scoped_release no_gil;
            dispatch_semaphore_wait(sem_, DISPATCH_TIME_FOREVER);
        }
        inflight_ = false;
        TORCH_CHECK(lastError_.empty(), "ANE async error: ", lastError_);

        const int L_pad = outH_ * outW_;
        const int L_real = lastLReal_;
        at::Tensor out;
        if (out_opt.has_value()) {
            out = out_opt.value();
            TORCH_CHECK(out.is_mps() && out.is_contiguous() && out.scalar_type() == at::kHalf &&
                            out.dim() == 2 && out.size(0) == L_real && out.size(1) == outC_,
                        "out buffer shape mismatch: expected [", L_real, ", ", outC_, "]");
        } else {
            out = at::empty({L_real, outC_}, at::TensorOptions().device(at::kMPS).dtype(at::kHalf));
        }

        @autoreleasepool {
            at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
            id<MTLBuffer> srcBuf = outTensor_->mtlBuf;
            id<MTLBuffer> dstBuf = getMTLBufferStorage(out);
            size_t dstOffset = getByteOffset(out);
            uint32_t cU = static_cast<uint32_t>(outC_);
            uint32_t lrU = static_cast<uint32_t>(L_real);
            uint32_t lpU = static_cast<uint32_t>(L_pad);

            // Encode NCHW->LC directly into PyTorch's active compute encoder (strict in-stream ordering!)
            dispatch_sync(stream->queue(), ^{
                id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
                [enc setComputePipelineState:gPsoNchwToLc];
                [enc setBuffer:srcBuf offset:0 atIndex:0];
                [enc setBuffer:dstBuf offset:dstOffset atIndex:1];
                [enc setBytes:&cU length:4 atIndex:2];
                [enc setBytes:&lrU length:4 atIndex:3];
                [enc setBytes:&lpU length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((lrU + 15) / 16, (cU + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                stream->endKernelCoalescing();
            });
        }
        return out;
    }

    at::Tensor forward_sync(const at::Tensor& x_lc, c10::optional<at::Tensor> out_opt = c10::nullopt) {
        launch_async(x_lc);
        return wait(out_opt);
    }

    double last_ane_ms() const { return lastAneMs_; }
    bool last_zero_copy() const { return lastZeroCopy_; }

private:
    int inC_, inH_, inW_;
    int outC_, outH_, outW_;
    int lastLReal_ = 0;
    MLModel* model_ = nil;
    NSString* inputName_ = nil;
    NSString* outputName_ = nil;
    std::unique_ptr<SharedANETensorObj> inTensor_;
    std::unique_ptr<SharedANETensorObj> outTensor_;
    dispatch_queue_t aneQueue_ = nullptr;
    dispatch_semaphore_t sem_ = nullptr;
    bool inflight_ = false;
    double lastAneMs_ = 0.0;
    bool lastZeroCopy_ = false;
    std::string lastError_;
};

void sync_queue() {
    py::gil_scoped_release no_gil;
    @autoreleasepool {
        at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
        stream->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
    }
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Zero-copy PyTorch MPS <-> CoreML ANE async offload bridge for suvadityamuk/idol-metal";
    py::class_<ANEOpRunner>(m, "ANEOpRunner")
        .def(py::init<const std::string&, int, int, int, int, int, int, const std::string&, const std::string&>(),
             py::arg("package_path"),
             py::arg("in_c"), py::arg("in_h"), py::arg("in_w"),
             py::arg("out_c"), py::arg("out_h"), py::arg("out_w"),
             py::arg("input_name") = "x",
             py::arg("output_name") = "y")
        .def("launch_async", &ANEOpRunner::launch_async, py::arg("x_lc"))
        .def("wait", &ANEOpRunner::wait, py::arg("out") = c10::nullopt)
        .def("forward_sync", &ANEOpRunner::forward_sync, py::arg("x_lc"), py::arg("out") = c10::nullopt)
        .def("last_ane_ms", &ANEOpRunner::last_ane_ms)
        .def("last_zero_copy", &ANEOpRunner::last_zero_copy);
    m.def("sync", &sync_queue);
}
