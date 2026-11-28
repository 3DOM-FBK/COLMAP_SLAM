#include "cslam/vloop/netvlad.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <dlfcn.h>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace cslam {

namespace {

bool cudaProviderBuilt() {
    const std::vector<std::string> providers = Ort::GetAvailableProviders();
    return std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
}

// True if the NVIDIA driver is loaded and sees at least one GPU. Checked before
// creating a CUDA session, because ONNX Runtime's CUDA provider crashes
// (instead of reporting an error) when there is no driver, e.g. a container
// started without the GPU.
bool cudaDevicePresent() {
    void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) return false;
    using InitFn = int (*)(unsigned int);
    using CountFn = int (*)(int*);
    const auto init = reinterpret_cast<InitFn>(dlsym(driver, "cuInit"));
    const auto count = reinterpret_cast<CountFn>(dlsym(driver, "cuDeviceGetCount"));
    int devices = 0;
    const bool ok = init && count && init(0) == 0 && count(&devices) == 0 && devices > 0;
    dlclose(driver);
    return ok;
}

}  // namespace

struct NetVLAD::Impl {
    Impl(const std::string& model_path, const std::string& requested_device, int num_threads)
        : env(ORT_LOGGING_LEVEL_WARNING, "netvlad"),
          memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (requested_device != "cuda" && requested_device != "cpu") {
            throw std::runtime_error("NetVLAD device must be cuda or cpu, not " + requested_device);
        }
        if (requested_device == "cuda") {
            try {
                session = makeSession(model_path, true, num_threads);
                device = "cuda";
            } catch (const Ort::Exception& e) {
                std::cerr << "NetVLAD: CUDA not available (" << e.what() << "), using the CPU\n";
            }
        }
        if (!session) {
            session = makeSession(model_path, false, num_threads);
            device = "cpu";
        }
    }

    std::unique_ptr<Ort::Session> makeSession(const std::string& model_path, bool cuda,
                                              int num_threads) {
        if (cuda && !cudaProviderBuilt()) {
            throw Ort::Exception("this ONNX Runtime build has no CUDA provider", ORT_FAIL);
        }
        if (cuda && !cudaDevicePresent()) {
            throw Ort::Exception("no NVIDIA driver or GPU found", ORT_FAIL);
        }
        Ort::SessionOptions options;
        options.SetInterOpNumThreads(1);
        if (num_threads > 0) options.SetIntraOpNumThreads(num_threads);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda) {
            const OrtApi& api = Ort::GetApi();
            OrtCUDAProviderOptionsV2* raw = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
            std::unique_ptr<OrtCUDAProviderOptionsV2, void (*)(OrtCUDAProviderOptionsV2*)> cuda_options(
                raw, [](OrtCUDAProviderOptionsV2* p) { Ort::GetApi().ReleaseCUDAProviderOptions(p); });
            // Input sizes are fixed during a run: let cuDNN pick the fastest
            // convolution algorithms once (during the warm-up). The GPU may be
            // shared with the odometry's learned features (ALIKED, XFeat):
            // memory pool grown by what is requested (not to the next power of
            // two), and no maximum cuDNN workspace.
            const char* keys[] = {"device_id", "arena_extend_strategy", "cudnn_conv_use_max_workspace",
                                  "cudnn_conv_algo_search"};
            const char* values[] = {"0", "kSameAsRequested", "0", "EXHAUSTIVE"};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda_options.get(), keys, values, 4));
            options.AppendExecutionProvider_CUDA_V2(*cuda_options);
        }
        return std::make_unique<Ort::Session>(env, model_path.c_str(), options);
    }

    Ort::Env env;  // must outlive the session
    Ort::MemoryInfo memory;
    std::unique_ptr<Ort::Session> session;
    std::string device;
};

NetVLAD::NetVLAD(const std::string& model_path, const std::string& device, int num_threads) {
    try {
        impl_ = std::make_unique<Impl>(model_path, device, num_threads);
    } catch (const Ort::Exception& e) {
        throw std::runtime_error("Cannot load NetVLAD model " + model_path + ": " + e.what() +
                                 "\n(export it with models/export_netvlad.py, see README.md)");
    }
}

NetVLAD::~NetVLAD() = default;

const std::string& NetVLAD::device() const { return impl_->device; }

cv::Mat NetVLAD::compute(const cv::Mat& image, cv::Size size) const {
    if (image.empty() || image.depth() != CV_8U) throw std::runtime_error("NetVLAD: 8-bit image expected");

    // Resize first (cheaper on one channel), then RGB 0-255 (the model
    // subtracts the mean itself).
    cv::Mat resized = image;
    if (size.area() > 0 && size != image.size()) {
        cv::resize(image, resized, size, 0, 0,
                   size.width < image.cols ? cv::INTER_AREA : cv::INTER_LINEAR);
    }
    cv::Mat rgb;
    if (resized.channels() == 1) cv::cvtColor(resized, rgb, cv::COLOR_GRAY2RGB);
    else cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // HWC uint8 -> NCHW float32.
    const int h = rgb.rows, w = rgb.cols;
    std::vector<float> input(3 * static_cast<size_t>(h) * w);
    std::vector<cv::Mat> planes;
    for (int c = 0; c < 3; ++c) planes.emplace_back(h, w, CV_32F, input.data() + c * h * w);
    cv::Mat rgb_f;
    rgb.convertTo(rgb_f, CV_32F);
    cv::split(rgb_f, planes);  // writes straight into `input`

    const std::array<int64_t, 4> shape{1, 3, h, w};
    Ort::Value tensor = Ort::Value::CreateTensor<float>(impl_->memory, input.data(), input.size(),
                                                        shape.data(), shape.size());
    const char* input_names[] = {"image"};
    const char* output_names[] = {"descriptor"};
    std::vector<Ort::Value> outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names,
                                                          &tensor, 1, output_names, 1);
    const float* data = outputs[0].GetTensorData<float>();
    return cv::Mat(1, kDim, CV_32F, const_cast<float*>(data)).clone();
}

}  // namespace cslam
