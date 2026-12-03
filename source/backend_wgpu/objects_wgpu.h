// objects_wgpu.h - concrete WebGPU objects behind the opaque VRI handles.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <webgpu/webgpu.h>

#include <vri/vri.h>

namespace vri::wgpu
{
    class DeviceWGPU;

    struct FenceWGPU;
    struct SubmissionCompletionWGPU
    {
        std::vector<std::pair<FenceWGPU*, uint64_t>> signals;
        WGPUQueueWorkDoneStatus                      status = WGPUQueueWorkDoneStatus_Error;
        std::atomic<bool>                            done {false};
    };

    // Completion records a queue makes when it is created, and the signal fences each holds, so that ordinary use
    // allocates nothing once warmed up. More signaling submissions in flight at once, or more signal fences in one
    // submission, grow the pool or the records once.
    constexpr size_t   kReservedCompletions = 8;
    constexpr uint32_t kReservedSignals     = 4;

    struct QueueWGPU
    {
        DeviceWGPU* device;
        WGPUQueue   queue;
        std::mutex  completionMutex;
        // Records of signaling submissions in submission order, and drained records kept for reuse: a steady frame
        // takes its record from spareCompletions instead of allocating one. A record is drained only once its
        // callback has run, which depends on how fast the GPU finishes, so how many are in flight at once varies.
        std::vector<std::unique_ptr<SubmissionCompletionWGPU>> completions;
        std::vector<std::unique_ptr<SubmissionCompletionWGPU>> spareCompletions;
        // The most signal fences one submission has carried. Every record taken is reserved to it, so a record that
        // has held fewer fences does not grow when drained records come back in another order.
        uint32_t signalCapacity = kReservedSignals;
        // QueueSubmit's command-buffer array, refilled on each submit; a queue is externally synchronized.
        std::vector<WGPUCommandBuffer> submitCommands;
    };

    struct CommandAllocatorWGPU
    {
        DeviceWGPU* device; // WebGPU has no command pool; thin wrapper
    };

    struct CommandBufferWGPU
    {
        DeviceWGPU*            device;
        WGPUCommandEncoder     encoder;     // valid between Begin and End
        WGPURenderPassEncoder  pass;        // valid between BeginRendering/EndRendering
        WGPUComputePassEncoder computePass; // lazily begun for dispatch; ended on any encoder-level op
        WGPUCommandBuffer      finished;    // produced by End, consumed by Submit
        VriPipelineLayout*     boundLayout;
        WGPURenderPipeline     boundPipeline;
        // Bounce buffers created to satisfy copyBufferToTexture's 256-byte bytesPerRow; held
        // until the GPU consumes them (released at the next BeginCommandBuffer).
        std::vector<WGPUBuffer> tempUploads;
        // CmdBeginRendering's color attachments, refilled on each pass so a steady frame allocates nothing.
        std::vector<WGPURenderPassColorAttachment> colorAttachments;
        // The push-constant bytes set so far. CmdSetConstants copies [0, size) in and writes the whole block,
        // so a partial update leaves the rest as last set. Grows only.
        std::vector<uint8_t> pushData;
    };

#if defined(__EMSCRIPTEN__)
    struct BufferWGPU;
    // One browser MapBufferAsync request, alive until wgpuBufferMapAsync's callback has run. DestroyBuffer cancels it
    // (VRI's callback runs there; the browser's later answer only frees this record), and destroying the device
    // clears `device` so that answer never reaches it.
    struct AsyncMapWGPU
    {
        DeviceWGPU*             device;
        BufferWGPU*             buffer;
        WGPUMapMode             mode;
        uint64_t                offset;
        uint64_t                range;
        VriBufferMappedCallback callback;
        void*                   userData;
        bool                    cancelled = false;
    };
#endif

    struct BufferWGPU
    {
        DeviceWGPU* device;
        WGPUBuffer  buffer;
        uint64_t    size;
        WGPUMapMode mapMode; // None / Read / Write (for MapBuffer)
        // Host-upload (write) buffers keep a CPU shadow and flush via wgpuQueueWriteBuffer on Unmap,
        // instead of wgpuBufferMapAsync. On the browser mapAsync forces an ASYNCIFY yield
        // (emscripten_sleep) every frame; queueWriteBuffer is synchronous, so a normal frame no longer
        // unwinds the wasm stack to await a map (also skips the async round-trip on native).
        uint8_t* shadow    = nullptr; // non-null => use the shadow + queueWriteBuffer path
        uint64_t mapOffset = 0;       // current MapBuffer range, flushed on Unmap
        uint64_t mapLen    = 0;
#if defined(__EMSCRIPTEN__)
        AsyncMapWGPU* pendingMap = nullptr; // the MapBufferAsync in flight, if any
#endif
    };

    struct TextureWGPU
    {
        DeviceWGPU*       device;
        WGPUTexture       texture;
        WGPUTextureFormat format;
        uint32_t          width;
        uint32_t          height;
        uint32_t          depth;
        uint32_t          mipNum;
        uint32_t          layerNum;
        uint32_t          texelSize;    // bytes per pixel, or per block of a compressed format
        uint32_t          blockDim = 1; // 4 for compressed formats
        bool              owned;
    };

    struct DescriptorWGPU
    {
        enum class Kind
        {
            TextureView,
            BufferView,
            Sampler
        } kind;
        DeviceWGPU*       device;
        WGPUTextureView   view;
        WGPUTextureFormat format = WGPUTextureFormat_Undefined; // for render-pass stencil-aspect detection
        WGPUSampler       sampler;
        const BufferWGPU* buffer;
        uint64_t          bufferOffset;
        uint64_t          bufferRange;
    };

    struct RangeInfoWGPU
    {
        uint32_t          binding;
        VriDescriptorType type;
        uint32_t          count;
    };

    struct PipelineLayoutWGPU
    {
        DeviceWGPU*                             device;
        WGPUPipelineLayout                      layout;
        std::vector<WGPUBindGroupLayout>        bindGroupLayouts;
        std::vector<std::vector<RangeInfoWGPU>> setRanges; // [set][range]
        // Push constants are emulated as a dynamic-offset uniform in a reserved bind group (group
        // == descriptorSetNum). pushBuffer is a RING: each CmdSetConstants writes the next slot and
        // binds it with a dynamic offset, so multiple per-draw push values in one pass each keep
        // their own value (a single fixed binding would collapse to the last queue-written value).
        // The buffer + bind group are created lazily in CmdSetConstants.
        bool          hasPush       = false;
        uint32_t      pushGroup     = 0;
        uint32_t      pushSize      = 0;
        uint32_t      pushStride    = 0; // per-slot stride (push size rounded up to the 256B dynamic-offset alignment)
        uint32_t      pushCursor    = 0; // next ring slot (monotonic, wraps mod the slot count)
        WGPUBuffer    pushBuffer    = nullptr;
        WGPUBindGroup pushBindGroup = nullptr;
    };

    struct DescriptorSetWGPU
    {
        DeviceWGPU*                        device;
        const PipelineLayoutWGPU*          layout;
        uint32_t                           setIndex;
        WGPUBindGroup                      bindGroup;
        std::vector<const DescriptorWGPU*> bound;
        bool                               dirty = true;
    };

    struct DescriptorPoolWGPU
    {
        DeviceWGPU*                     device; // WebGPU has no pool; owns the allocated sets
        std::vector<DescriptorSetWGPU*> sets;
    };

    struct PipelineWGPU
    {
        DeviceWGPU*         device;
        WGPURenderPipeline  render;
        WGPUComputePipeline compute;
        bool                isCompute;
        bool                stencilTest      = false; // set the stencil reference on bind
        uint32_t            stencilReference = 0;
    };

    struct FenceWGPU
    {
        DeviceWGPU*           device;
        std::atomic<uint64_t> value;
        uint64_t              submittedValue;
        std::atomic<bool>     failed {false};
    };

    struct QueryPoolWGPU
    {
        DeviceWGPU*  device;
        WGPUQuerySet querySet;
        WGPUBuffer   resolveBuffer; // QUERY_RESOLVE|COPY_SRC scratch; results land here then copy to the app buffer
        uint32_t     count;
    };
    inline VriQueryPool* ToHandle(QueryPoolWGPU* q) { return reinterpret_cast<VriQueryPool*>(q); }

    inline VriQueue*            ToHandle(QueueWGPU* q) { return reinterpret_cast<VriQueue*>(q); }
    inline VriCommandAllocator* ToHandle(CommandAllocatorWGPU* a) { return reinterpret_cast<VriCommandAllocator*>(a); }
    inline VriCommandBuffer*    ToHandle(CommandBufferWGPU* c) { return reinterpret_cast<VriCommandBuffer*>(c); }
    inline VriBuffer*           ToHandle(BufferWGPU* b) { return reinterpret_cast<VriBuffer*>(b); }
    inline VriTexture*          ToHandle(TextureWGPU* t) { return reinterpret_cast<VriTexture*>(t); }
    inline VriDescriptor*       ToHandle(DescriptorWGPU* d) { return reinterpret_cast<VriDescriptor*>(d); }
    inline VriPipelineLayout*   ToHandle(PipelineLayoutWGPU* p) { return reinterpret_cast<VriPipelineLayout*>(p); }
    inline VriPipeline*         ToHandle(PipelineWGPU* p) { return reinterpret_cast<VriPipeline*>(p); }
    inline VriFence*            ToHandle(FenceWGPU* f) { return reinterpret_cast<VriFence*>(f); }
    inline VriDescriptorPool*   ToHandle(DescriptorPoolWGPU* p) { return reinterpret_cast<VriDescriptorPool*>(p); }
    inline VriDescriptorSet*    ToHandle(DescriptorSetWGPU* s) { return reinterpret_cast<VriDescriptorSet*>(s); }
} // namespace vri::wgpu
