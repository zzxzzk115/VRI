// device_mtl.mm - native Metal device creation, capability query, interface table.

#include "device_mtl.h"
#include "core_mtl.h"
#include "swapchain_mtl.h"
#include "rt_mtl.h"
#include "meshshader_mtl.h"
#include "query_mtl.h"
#include "pipeline_cache_mtl.h"

#include "core/imgui_vri.h" // backend-agnostic built-in ImGui renderer (SPIR-V transpiled to MSL)

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vri::mtl
{
    namespace
    {
        // Metal API validation is switched on outside the program, before the device exists:
        // MTL_DEBUG_LAYER=1 (which Xcode's scheme option sets). VRI can only read that variable.
        bool MetalAPIValidation()
        {
            const char* layer = std::getenv("MTL_DEBUG_LAYER");
            return layer && std::strcmp(layer, "0") != 0;
        }
    } // namespace

    DeviceMTL::~DeviceMTL()
    {
        if (m_clearBufferPipeline) [m_clearBufferPipeline release];
        for (auto& dimension : m_clearTexturePipelines)
            for (auto pipeline : dimension)
                [pipeline release];
        // QueueMTL objects are members (not heap). Compute/Transfer own a dedicated MTLCommandQueue
        // (Graphics aliases m_queue); release those, then m_queue.
        for (int t = 0; t < VriQueueType_Count; ++t)
            if (m_queueObjs[t].queue && m_queueObjs[t].queue != m_queue) [m_queueObjs[t].queue release];
        if (m_queue) [m_queue release];
        if (m_eventListener)
            [m_eventListener release];
        if (m_device) [m_device release];
    }

    void DeviceMTL::ReportError(const char* message) const { Diagnostic(VriMessageSeverity_Error, message); }

    id<MTLComputePipelineState> DeviceMTL::ClearBufferPipeline()
    {
        if (m_clearBufferPipeline) return m_clearBufferPipeline;
        @autoreleasepool
        {
            NSString* source = @"#include <metal_stdlib>\nusing namespace metal;\n"
                "kernel void fill_words(device uint* words [[buffer(0)]],\n"
                "constant uint& value [[buffer(1)]], constant uint& count [[buffer(2)]],\n"
                "uint index [[thread_position_in_grid]]) { if (index < count) words[index] = value; }\n";
            NSError* error = nil;
            id<MTLLibrary> library = [m_device newLibraryWithSource:source options:nil error:&error];
            id<MTLFunction> function = [library newFunctionWithName:@"fill_words"];
            if (function)
                m_clearBufferPipeline = [m_device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            [library release];
            if (!m_clearBufferPipeline)
                ReportError(error ? error.description.UTF8String : "Create Metal storage-buffer clear pipeline failed");
        }
        return m_clearBufferPipeline;
    }

    id<MTLComputePipelineState> DeviceMTL::ClearTexturePipeline(uint32_t dimension, uint32_t component)
    {
        std::lock_guard lock(m_clearTextureMutex);
        auto& pipeline = m_clearTexturePipelines[dimension][component];
        if (pipeline) return pipeline;
        @autoreleasepool
        {
            NSString* types[] = {@"texture1d", @"texture1d_array", @"texture2d", @"texture2d_array", @"texture3d"};
            NSString* components[] = {@"float", @"uint", @"int"};
            NSString* bounds[] = {
                @"p.x < target.get_width()",
                @"p.x < target.get_width() && p.y < target.get_array_size()",
                @"p.x < target.get_width() && p.y < target.get_height()",
                @"p.x < target.get_width() && p.y < target.get_height() && p.z < target.get_array_size()",
                @"p.x < target.get_width() && p.y < target.get_height() && p.z < target.get_depth()"};
            NSString* coordinates[] = {@"p.x", @"p.x, p.y", @"p.xy", @"p.xy, p.z", @"p"};
            NSString* source = [NSString stringWithFormat:
                @"#include <metal_stdlib>\nusing namespace metal;\n"
                "kernel void fill_texture(%@<%@, access::write> target [[texture(0)]], "
                "constant %@4& value [[buffer(0)]], uint3 p [[thread_position_in_grid]]) "
                "{ if (%@) target.write(value, %@); }\n",
                types[dimension], components[component], components[component], bounds[dimension], coordinates[dimension]];
            NSError* error = nil;
            id<MTLLibrary> library = [m_device newLibraryWithSource:source options:nil error:&error];
            id<MTLFunction> function = [library newFunctionWithName:@"fill_texture"];
            if (function)
                pipeline = [m_device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            [library release];
            if (!pipeline)
                ReportError(error ? error.description.UTF8String : "Create Metal storage-texture clear pipeline failed");
        }
        return pipeline;
    }

    void DeviceMTL::Diagnostic(VriMessageSeverity severity, const char* message) const
    {
        if (m_callback.MessageCallback)
            m_callback.MessageCallback(m_callback.userArg, severity, message);
        else
            std::fprintf(stderr, "[VRI/Metal] %s\n", message);
    }

    VriResult DeviceMTL::Init(const VriDeviceCreationDesc& desc)
    {
        if (desc.callbackInterface)
            m_callback = *desc.callbackInterface;
        if (desc.enableValidation && !MetalAPIValidation())
            Diagnostic(VriMessageSeverity_Warning,
                       "validation was requested, but Metal API validation is off; it is switched on outside the "
                       "program with MTL_DEBUG_LAYER=1");

        @autoreleasepool
        {
            // OpenXR requires the device returned by its Metal graphics requirements.
            if (desc.nativeCreateInfo)
            {
                const auto* native = static_cast<const VriMetalCreateInfo*>(desc.nativeCreateInfo);
                if (native->api != VriGraphicsAPI_Metal || !native->device)
                    return VriResult_InvalidArgument;
                // Retained: the destructor releases m_device, as it does the system default device.
                m_device = [static_cast<id<MTLDevice>>(native->device) retain];
            }
            else
            {
                m_device = MTLCreateSystemDefaultDevice();
            }
            if (!m_device)
            {
                ReportError("MTLCreateSystemDefaultDevice returned nil");
                return VriResult_Unsupported;
            }
            [m_device retain]; // outlive the autorelease pool

            m_queue = [m_device newCommandQueue]; // +1 owned
            if (!m_queue)
            {
                ReportError("newCommandQueue failed");
                return VriResult_Failure;
            }
        }

        // Graphics uses the primary queue; Compute and Transfer each get their own MTLCommandQueue
        // so work submitted to them runs concurrently with graphics (async compute / async transfer).
        // Cross-queue ordering is via MTLSharedEvent timeline fences (see QueueSubmit).
        for (int t = 0; t < VriQueueType_Count; ++t)
        {
            m_queueObjs[t].device = this;
            m_queueObjs[t].queue = (t == VriQueueType_Graphics) ? m_queue : [m_device newCommandQueue];
            if (!m_queueObjs[t].queue) { ReportError("newCommandQueue (per-type) failed"); return VriResult_Failure; }
        }

        // ---- optional features: query -> grant -> report (bestEffort aware) ----
        // Metal has nothing to switch on at device creation, so granting is purely a capability
        // check; the feature bits still gate behaviour (CreatePipelineLayout consults hasBindless
        // before promoting a set to an argument buffer).
        const uint64_t requested = desc.enabledFeatures;
        uint64_t supported = 0;
        if (SupportsArgumentBufferBindless())
            supported |= VriFeature_Bindless;
        if ([m_device supportsRaytracing])
            supported |= VriFeature_RayQuery;
        if ([m_device supportsFamily:MTLGPUFamilyMetal3])
            supported |= VriFeature_MeshShader;
        if ((requested & ~supported) && desc.bestEffort == VRI_FALSE)
        {
            ReportError("requested features are not supported by Metal");
            return VriResult_Unsupported;
        }
        m_enabledFeatures = requested & supported;

        m_eventListener = [[MTLSharedEventListener alloc] init];
        if (!m_eventListener)
            return VriResult_Failure;
        FillDeviceDesc();
        m_desc.coordinates = desc.coordinates;
        FillRegistry();
        return VriResult_Success;
    }

    // True when descriptor sets can be expressed as Metal 3 argument buffers. Tier 2 is the
    // requirement that matters: it allows dynamic (non-uniform) indexing of an argument-buffer
    // array and lifts the per-stage resource ceiling, which is the whole point of the path.
    // MTLGPUFamilyMetal3 additionally guarantees the MSL 3.0 / gpuResourceID encoding the
    // backend writes by hand (see EncodeArgument).
    bool DeviceMTL::SupportsArgumentBufferBindless() const
    {
        return [m_device argumentBuffersSupport] >= MTLArgumentBuffersTier2 &&
               [m_device supportsFamily:MTLGPUFamilyMetal3];
    }

    void DeviceMTL::FillDeviceDesc()
    {
        m_desc = {};
        m_desc.graphicsAPI = VriGraphicsAPI_Metal;
        m_desc.nativeAPI   = VriGraphicsAPI_Metal;
        m_desc.nativeValidation = MetalAPIValidation() ? VRI_TRUE : VRI_FALSE;

        const char* name = [[m_device name] UTF8String];
        std::strncpy(m_desc.adapter.name, name ? name : "Metal Device", sizeof(m_desc.adapter.name) - 1);
        // Apple GPUs are integrated (unified memory); recommendedMaxWorkingSetSize ~ VRAM budget.
        m_desc.adapter.type = [m_device hasUnifiedMemory] ? VriAdapterType_Integrated : VriAdapterType_Discrete;
        m_desc.adapter.videoMemorySize = [m_device recommendedMaxWorkingSetSize];

        m_desc.apiVersionMajor = 3; // Metal 3 baseline on supported macOS
        m_desc.apiVersionMinor = 1;
        m_desc.viewportMaxNum = 16;
        m_desc.attachmentColorMaxNum = 8;
        m_desc.attachmentMaxDim = 16384;
        m_desc.texture1DMaxDim = 16384;
        m_desc.texture2DMaxDim = 16384;
        m_desc.texture3DMaxDim = 2048;
        m_desc.textureArrayLayerMaxNum = 2048;
        m_desc.bufferMaxSize = [m_device maxBufferLength];
        // Keep Vulkan-compatible alignments (callers align uploads/UBOs to these).
        m_desc.uploadBufferTextureRowAlignment = 256;
        m_desc.constantBufferOffsetAlignment = 256;
        m_desc.storageBufferOffsetAlignment = 32;

        for (int t = 0; t < VriQueueType_Count; ++t)
            m_desc.queueCount[t] = 1;
        // Compute has its own MTLCommandQueue (made with the device), so its command buffers may run alongside
        // graphics.
        m_desc.hasAsyncComputeQueue = VRI_TRUE;
        m_desc.hasComputeShader = VRI_TRUE;
        m_desc.hasClearStorageBuffer = VRI_TRUE;
        m_desc.hasClearStorageTexture = VRI_TRUE;
        m_desc.hasGeometryShader = VRI_FALSE; // Metal has no geometry stage
        m_desc.hasTessellation = VRI_FALSE;   // Metal tessellation differs from VK; not in MVP
        m_desc.hasCustomBorderColor = VRI_TRUE;
        // Inline ray query runs in a compute/fragment shader over MTLAccelerationStructure.
        // (hasRayTracing stays FALSE: Metal has no DXR-style RT pipeline / SBT.)
        m_desc.hasRayQuery = [m_device supportsRaytracing] ? VRI_TRUE : VRI_FALSE;
        // Mesh/object shaders require the Metal 3 family.
        m_desc.hasMeshShader = [m_device supportsFamily:MTLGPUFamilyMetal3] ? VRI_TRUE : VRI_FALSE;

        m_desc.enabledFeatures = m_enabledFeatures;
        m_desc.hasBindless     = (m_enabledFeatures & VriFeature_Bindless) ? VRI_TRUE : VRI_FALSE;
        if (m_desc.hasBindless)
        {
            // Tier 2 argument buffers address up to 500,000 resources per buffer on Apple GPUs,
            // and unique samplers are capped at 1024 device-wide. Reported so a renderer sizes
            // its material table against the device instead of against Metal's *direct* binding
            // limit of 128 textures per stage, which no longer applies on this path.
            m_desc.bindlessTextureMaxNum = 500000;
            m_desc.bindlessSamplerMaxNum = 1024;
        }

        // GPU queries: timestamps need the standard counter set + stage-boundary sampling; occlusion
        // (visibility result buffers) is always available. Apple GPUs expose no statistic counter set.
        // Metal samples encoder boundaries only, so it offers TimestampRange pools and no point timestamps.
        m_desc.hasTimestampQueries      = VRI_FALSE;
        m_desc.hasTimestampRangeQueries = ([m_device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] &&
                                           HasTimestampCounterSet()) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasPipelineStatistics      = VRI_FALSE;
        m_desc.hasCalibratedTimestamps    = VRI_TRUE; // [MTLDevice sampleTimestamps:gpuTimestamp:]

        // Multiview (single-pass stereo): SPIRV-Cross emits the instanced form (instances *= viewCount,
        // each view writes its array slice via [[render_target_array_index]]), which every Apple GPU
        // supports. maxViewCount is the viewMask bit width (the array-layer count is the real ceiling).
        m_desc.hasMultiview = [m_device supportsFamily:MTLGPUFamilyApple1] ? VRI_TRUE : VRI_FALSE;
        m_desc.maxViewCount = m_desc.hasMultiview ? 32 : 0;
        // Apple Silicon GPU timestamps are already in nanoseconds (same domain as sampleTimestamps).
        m_desc.timestampPeriodNanoseconds = m_desc.hasTimestampRangeQueries ? 1.0f : 0.0f;
    }

    bool DeviceMTL::HasTimestampCounterSet() const
    {
        for (id<MTLCounterSet> cs in [m_device counterSets])
            if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp])
                return true;
        return false;
    }

    void DeviceMTL::FillRegistry()
    {
        m_registry.Register(VRI_INTERFACE_CORE, GetCoreInterfaceMTL(), sizeof(VriCoreInterface));
        m_registry.Register(VRI_INTERFACE_INTEROP, GetInteropInterfaceMTL(), sizeof(VriInteropInterface));
        m_registry.Register(VRI_INTERFACE_SWAPCHAIN, GetSwapChainInterfaceMTL(), sizeof(VriSwapChainInterface));
        m_registry.Register(VRI_INTERFACE_QUERY, GetQueryInterfaceMTL(), sizeof(VriQueryInterface));
        m_registry.Register(
            VRI_INTERFACE_PIPELINE_CACHE, GetPipelineCacheInterfaceMTL(), sizeof(VriPipelineCacheInterface));
        m_registry.Register(VRI_INTERFACE_IMGUI, core::GetImguiInterface(), sizeof(VriImguiInterface));
        if (m_desc.hasRayQuery)
            m_registry.Register(VRI_INTERFACE_RAYTRACING, GetRayTracingInterfaceMTL(), sizeof(VriRayTracingInterface));
        if (m_desc.hasMeshShader)
            m_registry.Register(VRI_INTERFACE_MESHSHADER, GetMeshShaderInterfaceMTL(), sizeof(VriMeshShaderInterface));
    }

    core::DeviceBase* CreateDevice(const VriDeviceCreationDesc& desc, VriResult& outResult)
    {
        DeviceMTL* device = new DeviceMTL();
        outResult = device->Init(desc);
        if (outResult != VriResult_Success)
        {
            delete device;
            return nullptr;
        }
        return device;
    }
} // namespace vri::mtl
