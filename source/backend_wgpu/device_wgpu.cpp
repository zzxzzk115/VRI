#include "device_wgpu.h"
#include "core_wgpu.h"
#include "events_wgpu.h"
#include "query_wgpu.h"
#include "swapchain_wgpu.h"

#include "core/imgui_vri.h" // backend-agnostic built-in ImGui renderer

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <utility>

namespace vri::wgpu
{
    namespace
    {
#if !defined(__EMSCRIPTEN__)
        // The native APIs desktop WebGPU runs on, in the order they are asked for. Dawn is never left to choose,
        // which could give its Direct3D 11 or OpenGL backend (both are left out of webgpu-sdk's build anyway).
#if defined(_WIN32)
        constexpr WGPUBackendType kBackends[] = {WGPUBackendType_D3D12, WGPUBackendType_Vulkan};
#elif defined(__APPLE__)
        constexpr WGPUBackendType kBackends[] = {WGPUBackendType_Metal};
#else
        constexpr WGPUBackendType kBackends[] = {WGPUBackendType_Vulkan};
#endif
#endif

        // The API a WebGPU adapter is implemented on.
        VriGraphicsAPI ToNativeAPI(WGPUBackendType backend)
        {
            switch (backend)
            {
                case WGPUBackendType_WebGPU:
                    return VriGraphicsAPI_WebGPU;
                case WGPUBackendType_D3D11:
                    return VriGraphicsAPI_D3D11;
                case WGPUBackendType_D3D12:
                    return VriGraphicsAPI_D3D12;
                case WGPUBackendType_Metal:
                    return VriGraphicsAPI_Metal;
                case WGPUBackendType_Vulkan:
                    return VriGraphicsAPI_Vulkan;
                case WGPUBackendType_OpenGL:
                    return VriGraphicsAPI_OpenGL;
                case WGPUBackendType_OpenGLES:
                    return VriGraphicsAPI_OpenGLES;
                default: // Undefined, Null
                    return VriGraphicsAPI_None;
            }
        }

        // Copy a WGPUStringView into a fixed C buffer.
        void CopyStringView(char* dst, size_t dstSize, WGPUStringView sv)
        {
            if (!sv.data || dstSize == 0)
            {
                if (dstSize)
                    dst[0] = '\0';
                return;
            }
            size_t n = sv.length;
            if (n == WGPU_STRLEN)
                n = std::strlen(sv.data);
            if (n >= dstSize)
                n = dstSize - 1;
            std::memcpy(dst, sv.data, n);
            dst[n] = '\0';
        }

        // WebGPU validation errors are otherwise silent (they go to the browser devtools
        // console, which emrun does not forward). Route them to the app's message callback
        // (userdata1 = the device) so every backend surfaces native diagnostics uniformly -
        // matching VRI's "explicit, never silent" stance.
        void OnUncapturedError(const WGPUDevice*, WGPUErrorType type, WGPUStringView message, void* ud1, void*)
        {
            char buf[1024];
            std::snprintf(buf,
                          sizeof(buf),
                          "uncaptured error (type %d): %.*s",
                          static_cast<int>(type),
                          static_cast<int>(message.length),
                          message.data ? message.data : "");
            if (const auto* dev = static_cast<const DeviceWGPU*>(ud1))
                dev->Diagnostic(VriMessageSeverity_Error, buf);
            else
                std::fprintf(stderr, "[VRI/WGPU] %s\n", buf);
        }
    } // namespace

    DeviceWGPU::~DeviceWGPU()
    {
#if defined(__EMSCRIPTEN__)
        // A buffer outliving its device is the caller's error, but the browser's answer to its in-flight map must
        // not reach the destroyed device.
        for (AsyncMapWGPU* request : m_pendingMaps)
            request->device = nullptr;
        if (m_queue)
            SettleQueue(m_instance, m_queue);
#else
        if (m_queue)
        {
            SettleQueue(m_instance, m_queue);
            // Waiting ran only that callback. The earlier submissions' callbacks would run at a later ProcessEvents,
            // or when the instance is released (Dawn's EventManager::~EventManager, with CallbackCancelled) - after
            // their records are gone if a WebGPU object the caller leaked keeps the instance alive. Run them now.
            const auto pending = [this] {
                std::lock_guard lock(m_queueObj.completionMutex);
                return std::ranges::any_of(m_queueObj.completions, [](const auto& completion) {
                    return !completion->done.load(std::memory_order_acquire);
                });
            };
            while (pending())
                PumpInstance(m_instance);
        }
#endif
        // Release the queue too (wgpuDeviceGetQueue returns an owned ref that holds the
        // device alive); without this the device + its memory leak across create/destroy
        // cycles, exhausting limited adapters (CI software WebGPU OOMs).
        if (m_queue)
            wgpuQueueRelease(m_queue);
        if (m_device)
            wgpuDeviceRelease(m_device);
        if (m_adapter)
            wgpuAdapterRelease(m_adapter);
        if (m_instance)
            wgpuInstanceRelease(m_instance);
    }

    void DeviceWGPU::ReportError(const char* message) const { Diagnostic(VriMessageSeverity_Error, message); }
    void DeviceWGPU::ReportWarning(const char* message) const { Diagnostic(VriMessageSeverity_Warning, message); }

    void DeviceWGPU::Diagnostic(VriMessageSeverity severity, const char* message) const
    {
        if (m_callback.MessageCallback)
            m_callback.MessageCallback(m_callback.userArg, severity, message);
        else
            std::fprintf(stderr, "[VRI/WGPU] %s\n", message);
    }

    VriResult DeviceWGPU::Init(const VriDeviceCreationDesc& desc)
    {
        if (desc.callbackInterface)
            m_callback = *desc.callbackInterface;
        if (!CanWait())
        {
            ReportWarning("a browser WebGPU device is created asynchronously: use vriCreateDeviceAsync, or link the "
                          "program with -sASYNCIFY");
            return VriResult_Unsupported;
        }

        struct Pending
        {
            bool      done   = false;
            VriResult result = VriResult_Failure;
        } pending;
        InitAsync(
            desc,
            [](void* userData, VriResult result) {
                auto* p   = static_cast<Pending*>(userData);
                p->result = result;
                p->done   = true;
            },
            &pending);
        for (int i = 0; i < 100000 && !pending.done; ++i)
            PumpInstance(m_instance);
        if (!pending.done)
        {
            ReportError("the WebGPU adapter or device request did not complete");
            return VriResult_Failure;
        }
        return pending.result;
    }

    void DeviceWGPU::InitAsync(const VriDeviceCreationDesc& desc, InitCallback done, void* userData)
    {
        if (desc.callbackInterface)
            m_callback = *desc.callbackInterface;
        m_initDone     = done;
        m_initUserData = userData;
        m_coordinates  = desc.coordinates;
        if (desc.enabledFeatures && desc.bestEffort == VRI_FALSE)
        {
            const std::string message =
                "requested features are not supported by WebGPU: " + core::FeatureNames(desc.enabledFeatures);
            ReportError(message.c_str());
            FinishInit(VriResult_Unsupported);
            return;
        }

#if defined(__EMSCRIPTEN__)
        // emdawnwebgpu answers a browser without a `gpu` property on navigator, but throws out of the program when
        // the property is there and undefined.
        if (!EM_ASM_INT({ return typeof navigator != 'undefined' && !!navigator.gpu; }))
        {
            ReportWarning("the browser has no WebGPU (navigator.gpu is not available)");
            FinishInit(VriResult_Unsupported);
            return;
        }
#endif

        WGPUInstanceDescriptor instanceDesc = {};
#if !defined(__EMSCRIPTEN__)
        // Blocking waits (fences, MapBuffer, QueueWaitIdle) wait on futures with wgpuInstanceWaitAny.
        const WGPUInstanceFeatureName timedWaitAny = WGPUInstanceFeatureName_TimedWaitAny;
        instanceDesc.requiredFeatureCount          = 1;
        instanceDesc.requiredFeatures              = &timedWaitAny;
#endif
        m_instance = wgpuCreateInstance(&instanceDesc);
        if (!m_instance)
        {
            ReportError("wgpuCreateInstance failed");
            FinishInit(VriResult_Failure);
            return;
        }
        RequestAdapter();
    }

    void DeviceWGPU::RequestAdapter()
    {
        WGPURequestAdapterOptions aopts = {};
        aopts.powerPreference           = WGPUPowerPreference_HighPerformance;
#if !defined(__EMSCRIPTEN__)
        aopts.backendType = kBackends[m_backendIndex];
#endif
        WGPURequestAdapterCallbackInfo acb = {};
        acb.mode                           = kCallbackMode;
        acb.callback                       = OnAdapter;
        acb.userdata1                      = this;
        wgpuInstanceRequestAdapter(m_instance, &aopts, acb);
    }

    void DeviceWGPU::OnAdapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView, void* ud1, void*)
    {
        auto* self = static_cast<DeviceWGPU*>(ud1);
        if (status != WGPURequestAdapterStatus_Success || !adapter)
        {
#if defined(__EMSCRIPTEN__)
            self->ReportError("no WebGPU adapter");
#else
            if (++self->m_backendIndex < std::size(kBackends))
            {
                self->RequestAdapter();
                return;
            }
            self->ReportError("no WebGPU adapter (desktop WebGPU runs on Direct3D 12 or Vulkan on Windows, Vulkan on "
                              "Linux, Metal on macOS)");
#endif
            self->FinishInit(VriResult_Failure);
            return;
        }
        self->m_adapter = adapter;
        self->RequestDevice();
    }

    void DeviceWGPU::RequestDevice()
    {
        // No timestamp queries: VRI's CmdWriteTimestamp records at any point of an encoder, which WebGPU allows only
        // inside passes. Dawn writes encoder timestamps only with its allow_unsafe_apis toggle, which VRI does not
        // turn on, so desktop WebGPU reports them unsupported as the browser does.
        WGPUDeviceDescriptor deviceDesc                  = {};
        deviceDesc.uncapturedErrorCallbackInfo.callback  = OnUncapturedError;
        deviceDesc.uncapturedErrorCallbackInfo.userdata1 = this;
        // At most: float32-filterable, three compression families. Storage textures stay within core WebGPU (read-write
        // for the r32 formats only), which is what GetFormatSupport reports.
        WGPUFeatureName requiredFeatures[4] = {};
        uint32_t        featureCount        = 0;
        // 32-bit float textures are filterable where the adapter allows it; without the feature they are only
        // loaded, or sampled with a non-filtering sampler.
        m_hasFloat32Filterable = wgpuAdapterHasFeature(m_adapter, WGPUFeatureName_Float32Filterable) != 0;
        if (m_hasFloat32Filterable)
            requiredFeatures[featureCount++] = WGPUFeatureName_Float32Filterable;
        // Every compressed family the adapter has: desktop GPUs offer BC, mobile and Apple GPUs ETC2 and ASTC.
        for (const WGPUFeatureName compression : {WGPUFeatureName_TextureCompressionBC,
                                                  WGPUFeatureName_TextureCompressionETC2,
                                                  WGPUFeatureName_TextureCompressionASTC})
        {
            if (wgpuAdapterHasFeature(m_adapter, compression) != 0)
                requiredFeatures[featureCount++] = compression;
        }
        deviceDesc.requiredFeatures       = featureCount ? requiredFeatures : nullptr;
        deviceDesc.requiredFeatureCount   = featureCount;
        WGPURequestDeviceCallbackInfo dcb = {};
        dcb.mode                          = kCallbackMode;
        dcb.callback                      = OnDevice;
        dcb.userdata1                     = this;
        wgpuAdapterRequestDevice(m_adapter, &deviceDesc, dcb);
    }

    void DeviceWGPU::OnDevice(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView, void* ud1, void*)
    {
        auto* self = static_cast<DeviceWGPU*>(ud1);
        if (status != WGPURequestDeviceStatus_Success || !device)
        {
            self->ReportError("wgpuAdapterRequestDevice failed");
            self->FinishInit(VriResult_Failure);
            return;
        }
        self->m_device          = device;
        self->m_queue           = wgpuDeviceGetQueue(device);
        self->m_queueObj.device = self;
        self->m_queueObj.queue  = self->m_queue;
        self->m_queueObj.completions.reserve(kReservedCompletions);
        self->m_queueObj.spareCompletions.reserve(kReservedCompletions);
        for (size_t i = 0; i < kReservedCompletions; ++i)
        {
            auto record = std::make_unique<SubmissionCompletionWGPU>();
            record->signals.reserve(kReservedSignals);
            self->m_queueObj.spareCompletions.push_back(std::move(record));
        }

        self->FillDeviceDesc();
        self->m_desc.coordinates = self->m_coordinates;
        self->FillRegistry();
        self->FinishInit(VriResult_Success);
    }

    void DeviceWGPU::FinishInit(VriResult result)
    {
        // Last statement: the callback may delete this device.
        const InitCallback done = std::exchange(m_initDone, nullptr);
        done(m_initUserData, result);
    }

    void DeviceWGPU::FillDeviceDesc()
    {
        m_desc             = {};
        m_desc.graphicsAPI = VriGraphicsAPI_WebGPU;
        // No VriFeatureBits feature exists on WebGPU: a best-effort request is granted nothing.
        m_desc.enabledFeatures = 0;
        // Buffer/texture copy layouts require aligned rows in both transfer directions.
        m_desc.uploadBufferTextureRowAlignment = 256;

        WGPUAdapterInfo info = {};
        wgpuAdapterGetInfo(m_adapter, &info);
        CopyStringView(m_desc.adapter.name, sizeof(m_desc.adapter.name), info.device);
        m_desc.adapter.deviceId = info.deviceID;
        m_desc.adapter.vendorId = info.vendorID;
        m_desc.nativeAPI        = ToNativeAPI(info.backendType);
        m_desc.nativeValidation = VRI_TRUE; // WebGPU validates every call; errors reach OnUncapturedError
        switch (info.adapterType)
        {
            case WGPUAdapterType_DiscreteGPU:
                m_desc.adapter.type = VriAdapterType_Discrete;
                break;
            case WGPUAdapterType_IntegratedGPU:
                m_desc.adapter.type = VriAdapterType_Integrated;
                break;
            case WGPUAdapterType_CPU:
                m_desc.adapter.type = VriAdapterType_Software;
                break;
            default:
                m_desc.adapter.type = VriAdapterType_Unknown;
                break;
        }
        wgpuAdapterInfoFreeMembers(info);

        // The device was created with the core default limits, which are lower than the adapter's.
        WGPULimits limits = {};
        if (wgpuDeviceGetLimits(m_device, &limits) == WGPUStatus_Success)
        {
            m_desc.texture1DMaxDim               = limits.maxTextureDimension1D;
            m_desc.texture2DMaxDim               = limits.maxTextureDimension2D;
            m_desc.texture3DMaxDim               = limits.maxTextureDimension3D;
            m_desc.textureArrayLayerMaxNum       = limits.maxTextureArrayLayers;
            m_desc.attachmentColorMaxNum         = limits.maxColorAttachments;
            m_desc.bufferMaxSize                 = limits.maxBufferSize;
            m_desc.constantBufferOffsetAlignment = limits.minUniformBufferOffsetAlignment;
            m_desc.storageBufferOffsetAlignment  = limits.minStorageBufferOffsetAlignment;
            m_maxImmediateSize                   = limits.maxImmediateSize;
        }
        m_desc.viewportMaxNum = 1;
        for (int t = 0; t < VriQueueType_Count; ++t)
            m_desc.queueCount[t] = 1;
        // Every queue type is the device's one WebGPU queue.
        m_desc.hasAsyncComputeQueue = VRI_FALSE;
        // WebGPU compute is wired (CreateComputePipeline + compute pass / CmdDispatch).
        m_desc.hasComputeShader = VRI_TRUE;
        // CmdClearStorageTexture copies from a buffer: the formats WebGPU stores, on CopyDst textures.
        m_desc.hasClearStorageTexture = VRI_TRUE;
        // WebGPU has no geometry or tessellation stages.
        m_desc.hasGeometryShader = VRI_FALSE;
        m_desc.hasTessellation   = VRI_FALSE;
        // No point timestamps (see RequestDevice).
        m_desc.hasTimestampQueries        = VRI_FALSE;
        m_desc.timestampPeriodNanoseconds = 0.0f;
        // Slang declares push constants as immediate data, behind `requires immediate_address_space;`. A browser
        // without that WGSL language feature still creates the device; only pipelines with push constants are refused.
        m_hasImmediates =
            wgpuInstanceHasWGSLLanguageFeature(m_instance, WGPUWGSLLanguageFeatureName_ImmediateAddressSpace) != 0;
    }

    void DeviceWGPU::FillRegistry()
    {
        m_registry.Register(VRI_INTERFACE_CORE, GetCoreInterfaceWGPU(), sizeof(VriCoreInterface));
        m_registry.Register(VRI_INTERFACE_SWAPCHAIN, GetSwapChainInterfaceWGPU(), sizeof(VriSwapChainInterface));
        m_registry.Register(VRI_INTERFACE_QUERY, GetQueryInterfaceWGPU(), sizeof(VriQueryInterface));
        m_registry.Register(VRI_INTERFACE_IMGUI, core::GetImguiInterface(), sizeof(VriImguiInterface));
    }

    core::DeviceBase* CreateDevice(const VriDeviceCreationDesc& desc, VriResult& outResult)
    {
        DeviceWGPU* device = new DeviceWGPU();
        outResult          = device->Init(desc);
        if (outResult != VriResult_Success)
        {
            delete device;
            return nullptr;
        }
        return device;
    }

    void CreateDeviceAsync(const VriDeviceCreationDesc& desc, DeviceCreatedCallback done, void* userData)
    {
#if defined(__EMSCRIPTEN__)
        struct Creation
        {
            DeviceWGPU*           device;
            DeviceCreatedCallback done;
            void*                 userData;
        };
        auto* creation = new Creation {new DeviceWGPU(), done, userData};
        creation->device->InitAsync(
            desc,
            [](void* ud, VriResult result) {
                const std::unique_ptr<Creation> c(static_cast<Creation*>(ud));
                if (result != VriResult_Success)
                {
                    delete c->device;
                    c->done(c->userData, result, nullptr);
                    return;
                }
                c->done(c->userData, VriResult_Success, c->device);
            },
            creation);
#else
        // Natively the callbacks run only while the instance's events are processed, which the
        // synchronous Init does.
        VriResult         result = VriResult_Failure;
        core::DeviceBase* device = CreateDevice(desc, result);
        done(userData, result, device);
#endif
    }
} // namespace vri::wgpu
