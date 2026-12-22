// objects_d3d12.h - concrete D3D12 objects behind the opaque VRI handles.
//
// The D3D12 backend targets VRI's explicit model directly (command lists, descriptor
// heaps, resource-state barriers) - no emulation, unlike GL. Resources track their
// current D3D12_RESOURCE_STATES so CmdBarrier can emit transition barriers.
#pragma once

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <vri/vri.h>

namespace vri::d3d12
{
    using Microsoft::WRL::ComPtr;

    class DeviceD3D12;

    struct QueueD3D12
    {
        DeviceD3D12*               device = nullptr;
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12Fence>        idleFence; // for QueueWaitIdle / DeviceWaitIdle
        void*                      idleEvent = nullptr;
        uint64_t                   idleValue = 0;
        // QueueSubmit's list array, refilled on each submit so a steady frame allocates nothing; a queue is
        // externally synchronized, so one is enough.
        std::vector<ID3D12CommandList*> submitLists;
    };

    // GPU memory allocation (an ID3D12Heap) for the explicit AllocateMemory / BindMemory path.
    // Placed resources are created into this heap at bind time (CreatePlacedResource).
    struct MemoryD3D12
    {
        DeviceD3D12*       device = nullptr;
        ComPtr<ID3D12Heap> heap;
        D3D12_HEAP_TYPE    heapType = D3D12_HEAP_TYPE_DEFAULT;
    };

    struct BufferD3D12
    {
        VriBufferUsageFlags    usage  = 0;
        DeviceD3D12*           device = nullptr;
        ComPtr<ID3D12Resource> resource;
        uint64_t               size            = 0;
        uint32_t               structureStride = 0; // element size of a structured buffer view; 0 = raw
        D3D12_HEAP_TYPE        heapType        = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_STATES  state           = D3D12_RESOURCE_STATE_COMMON;
        void*                  mapped          = nullptr; // persistent CPU pointer for upload/readback heaps
        // Explicit-memory path: created UNBOUND (VriMemoryLocation_Undefined); the resource is made
        // at BindBufferMemory via CreatePlacedResource from the saved desc.
        D3D12_RESOURCE_DESC placedDesc = {};
        bool                deferred   = false;
        bool                wantsUav   = false; // storage buffer -> track as UNORDERED_ACCESS after bind
    };

    struct TextureD3D12
    {
        DeviceD3D12*           device = nullptr;
        ComPtr<ID3D12Resource> resource;
        DXGI_FORMAT            format = DXGI_FORMAT_UNKNOWN; // resource format (TYPELESS for a sampled depth target)
        DXGI_FORMAT dsvFormat         = DXGI_FORMAT_UNKNOWN; // typed depth format for the DSV (== format if not depth)
        DXGI_FORMAT srvFormat         = DXGI_FORMAT_UNKNOWN; // typed format for the SRV (R32_FLOAT for sampled D32)
        D3D12_RESOURCE_DIMENSION dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        uint32_t                 width = 0, height = 0, depth = 1;
        uint32_t                 mipNum = 1, layerNum = 1;
        uint32_t                 texelSize      = 0;
        uint32_t                 sampleCount    = 1;     // >1 => multisample (TEXTURE2DMS views)
        bool                     isRenderTarget = false; // created with ALLOW_RENDER_TARGET (RTV-capable)
        bool                     isDepthStencil = false; // created with ALLOW_DEPTH_STENCIL (DSV-capable)
        // Created with VriTextureUsage_ConcurrentQueues: every command list returns it to COMMON,
        // the state each queue can transition from (see CommandBufferD3D12::concurrentTextures).
        bool concurrent = false;
        // Tracked state per subresource (mip + layer * mipNum; both planes of a depth-stencil
        // format share it), so one mip can be read while another is written.
        std::vector<D3D12_RESOURCE_STATES> states;
        void ResetStates(D3D12_RESOURCE_STATES s) { states.assign(size_t(mipNum) * layerNum, s); }
        // Explicit-memory path: created UNBOUND (VriMemoryLocation_Undefined); the resource is made
        // at BindTextureMemory via CreatePlacedResource from the saved desc + optional clear value.
        D3D12_RESOURCE_DESC placedDesc  = {};
        D3D12_CLEAR_VALUE   placedClear = {};
        bool                hasClear    = false;
        bool                deferred    = false;
    };

    // A view/sampler. RTV/DSV live in CPU-only heaps; SRV/CBV/UAV in a shader-visible
    // heap (later). Phase 1 needs RTV; phase 3a adds the constant-buffer view (bound as a
    // root CBV by GPU address, so no descriptor heap slot).
    struct DescriptorD3D12
    {
        enum class Kind
        {
            TextureRtv,
            TextureSrv,
            BufferView,
            Sampler
        } kind                                 = Kind::TextureRtv;
        DeviceD3D12*              device       = nullptr;
        const TextureD3D12*       texture      = nullptr;
        const BufferD3D12*        buffer       = nullptr;
        uint64_t                  bufferOffset = 0;
        uint64_t                  bufferSize   = 0;
        uint32_t                  mip          = 0; // first mip of a texture view
        uint32_t                  mipNum       = 1; // texture view: mips from `mip` (resolved, never 0)
        uint32_t                  baseLayer    = 0;
        uint32_t                  layerNum     = 1; // texture view: layers from baseLayer (resolved)
        VriTextureViewType        viewType     = VriTextureViewType_2D; // SRV dimension (cube vs 2d/2darray)
        VriSamplerDesc            sampler      = {}; // for Kind::Sampler (built into the sampler heap at update)
        D3D12_GPU_VIRTUAL_ADDRESS accelAddress = 0;  // for an acceleration-structure SRV (TLAS)

        // RTV or DSV slot: made the first time the view is an attachment (DeviceD3D12::AttachmentView),
        // held until DestroyDescriptor. A view that is only sampled never takes one.
        mutable D3D12_CPU_DESCRIPTOR_HANDLE cpu        = {};
        bool                                cpuIsDepth = false; // `cpu` is in the DSV heap
    };

    // Flattened pipeline-layout binding: a VRI (set, binding) -> its D3D12 binding slot.
    // Constant buffers -> root CBV (rootParam). SRV/sampler -> a per-set descriptor table
    // (the set's table root param) at heapOffset within that table (per-type from 0).
    struct LayoutBindingD3D12
    {
        uint32_t          set        = 0;
        uint32_t          binding    = 0;
        VriDescriptorType type       = VriDescriptorType_ConstantBuffer;
        uint32_t          rootParam  = 0; // root CBV param (CBV) or table root param (SRV/sampler)
        uint32_t          heapOffset = 0; // SRV/sampler: slot within the set's heap block
    };

    // Per-set descriptor-table info: an SRV/UAV table and/or a sampler table.
    struct LayoutSetD3D12
    {
        uint32_t set               = 0;
        int      srvTableParam     = -1;
        uint32_t srvCount          = 0;
        int      samplerTableParam = -1;
        uint32_t samplerCount      = 0;
    };

    // A descriptor pool owns two shader-visible heaps (CBV/SRV/UAV + sampler) that
    // descriptor sets sub-allocate from via a bump cursor.
    // A range of descriptors in one of the device's shared shader-visible heaps.
    struct DescriptorBlockD3D12
    {
        uint32_t offset = 0;
        uint32_t count  = 0;
    };

    // A descriptor pool owns one block of each shared shader-visible heap (see
    // DeviceD3D12::ShaderVisibleHeap); its sets bump-allocate within the blocks.
    struct DescriptorPoolD3D12
    {
        DeviceD3D12*         device = nullptr;
        DescriptorBlockD3D12 srvBlock;                     // in the CBV/SRV/UAV heap
        DescriptorBlockD3D12 samplerBlock;                 // in the sampler heap
        uint32_t             srvSize = 0, samplerSize = 0; // descriptor increments
        uint32_t             srvNext = 0, samplerNext = 0; // bump cursors within the blocks
    };

    struct CommandBufferD3D12;

    struct CommandAllocatorD3D12
    {
        DeviceD3D12*                   device = nullptr;
        ComPtr<ID3D12CommandAllocator> allocator;
        D3D12_COMMAND_LIST_TYPE        listType =
            D3D12_COMMAND_LIST_TYPE_DIRECT; // engine the lists target (matches its queue)
        // The command buffers created from this allocator; VRI has no per-buffer destroy, so they are freed with it.
        std::vector<CommandBufferD3D12*> buffers;
    };

    struct PipelineD3D12;
    struct PipelineLayoutD3D12;

    struct CommandBufferD3D12
    {
        DeviceD3D12*                      device = nullptr;
        ComPtr<ID3D12GraphicsCommandList> list;
        CommandAllocatorD3D12*            allocator     = nullptr;
        D3D12_CPU_DESCRIPTOR_HANDLE       rtvs[8]       = {}; // bound color RTVs for the active pass
        uint32_t                          rtvCount      = 0;
        const PipelineD3D12*              boundPipeline = nullptr; // for vertex-buffer strides at draw
        const PipelineLayoutD3D12*        boundLayout   = nullptr; // for push constants (root 32-bit constants)
        // Last shader-visible heaps bound by CmdSetDescriptorSet, so a clear's transient heap swap
        // (ClearUnorderedAccessView) can be restored without disturbing the app's bindings.
        ID3D12DescriptorHeap* boundSrvHeap     = nullptr;
        ID3D12DescriptorHeap* boundSamplerHeap = nullptr;
        // Vertex buffers are recorded here and flushed to IASetVertexBuffers at draw time: a D3D12
        // vertex-buffer view needs the per-stream stride, which lives in the pipeline, so binding must
        // wait until the pipeline is current - regardless of whether the app sets buffers or pipeline
        // first (other backends accept either order). A pipeline change also re-flushes (stride may
        // differ). Without this the stride would come from whatever pipeline happened to be bound.
        struct PendingVB
        {
            D3D12_GPU_VIRTUAL_ADDRESS address = 0;
            UINT                      size    = 0;
            bool                      set     = false;
        };
        PendingVB pendingVBs[8] = {};
        bool      vbDirty       = false;
        // MSAA color attachments to resolve at EndRendering (src multisample -> dst single).
        struct PendingResolve
        {
            TextureD3D12* src;
            TextureD3D12* dst;
        };
        PendingResolve resolves[8]  = {};
        uint32_t       resolveCount = 0;
        // Bounce upload buffers created to satisfy D3D12's 256-byte row-pitch / 512-byte
        // offset alignment for buffer->texture copies; kept alive until the GPU consumes them
        // (cleared at the next BeginCommandBuffer, after the caller has waited on the fence).
        std::vector<ComPtr<ID3D12Resource>> tempUploads;
        // Concurrent-queue textures this list moved out of COMMON. EndCommandBuffer returns them to
        // COMMON: a list on another queue type may not name the states this one used (a compute
        // list cannot transition from PIXEL_SHADER_RESOURCE), and reads promote from COMMON.
        std::vector<TextureD3D12*> concurrentTextures;
        // Native arrays the Cmd* calls translate into, refilled on each call so a steady frame allocates nothing.
        std::vector<D3D12_RESOURCE_BARRIER> transitionBarriers;
        std::vector<D3D12_VIEWPORT>         viewports;
        std::vector<D3D12_RECT>             scissors;
    };

    struct FenceD3D12
    {
        DeviceD3D12*        device = nullptr;
        ComPtr<ID3D12Fence> fence;
    };

    struct QueryPoolD3D12
    {
        DeviceD3D12*            device = nullptr;
        ComPtr<ID3D12QueryHeap> heap;
        D3D12_QUERY_TYPE        queryType = D3D12_QUERY_TYPE_TIMESTAMP;
        VriQueryType            type      = VriQueryType_Timestamp;
        uint32_t                count     = 0;
    };
    inline VriQueryPool* ToHandle(QueryPoolD3D12* q) { return reinterpret_cast<VriQueryPool*>(q); }

    // 64-bit FNV-1a, used to derive stable pipeline-cache PSO names from shader bytecode + state.
    inline uint64_t Fnv1a(const void* data, size_t size, uint64_t seed = 0xcbf29ce484222325ull)
    {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i)
            seed = (seed ^ p[i]) * 0x100000001b3ull;
        return seed;
    }

    struct PipelineCacheD3D12
    {
        DeviceD3D12*                  device = nullptr;
        ComPtr<ID3D12PipelineLibrary> lib;
        // D3D12 requires the blob passed to CreatePipelineLibrary to stay alive for the library's
        // lifetime, so the seed is copied and held here.
        std::vector<uint8_t> seed;
    };
    inline VriPipelineCache*   ToHandle(PipelineCacheD3D12* p) { return reinterpret_cast<VriPipelineCache*>(p); }
    inline PipelineCacheD3D12* PipeCache(VriPipelineCache* h) { return reinterpret_cast<PipelineCacheD3D12*>(h); }

    struct PipelineLayoutD3D12
    {
        DeviceD3D12*                    device = nullptr;
        ComPtr<ID3D12RootSignature>     rootSig;
        std::vector<LayoutBindingD3D12> bindings;
        std::vector<LayoutSetD3D12>     sets;
        // Declared for the compute stage only: bound on the compute root even before a pipeline is.
        bool computeOnly = false;
        // Push constants -> a root 32-bit-constants parameter (SetGraphicsRoot32BitConstants).
        bool     hasPush       = false;
        uint32_t pushRootParam = 0;
        uint32_t push32Count   = 0;
        // Stable hash of the serialized root signature, folded into the pipeline-cache PSO name so
        // a cached pipeline is keyed by its full definition (not a per-run pointer).
        uint64_t rootSigHash = 0;

        const LayoutBindingD3D12* Find(uint32_t set, uint32_t binding) const
        {
            for (const LayoutBindingD3D12& b : bindings)
                if (b.set == set && b.binding == binding)
                    return &b;
            return nullptr;
        }
        const LayoutSetD3D12* FindSet(uint32_t set) const
        {
            for (const LayoutSetD3D12& s : sets)
                if (s.set == set)
                    return &s;
            return nullptr;
        }
    };

    // CPU-side descriptor set: records which view sits at each binding (like the GL
    // backend). At CmdSetDescriptorSet the recorded views are bound as root arguments.
    struct DescriptorSetD3D12
    {
        DeviceD3D12*               device   = nullptr;
        DescriptorPoolD3D12*       pool     = nullptr;
        const PipelineLayoutD3D12* layout   = nullptr;
        uint32_t                   setIndex = 0;
        // Root CBV / UAV binding -> GPU address, captured at UpdateDescriptorRanges like a table
        // descriptor is copied, so the view may be destroyed once written.
        std::unordered_map<uint32_t, D3D12_GPU_VIRTUAL_ADDRESS> rootAddresses;
        // base of this set's blocks in the pool's shader-visible heaps (SRV + sampler).
        D3D12_CPU_DESCRIPTOR_HANDLE srvCpu     = {};
        D3D12_GPU_DESCRIPTOR_HANDLE srvGpu     = {};
        D3D12_CPU_DESCRIPTOR_HANDLE samplerCpu = {};
        D3D12_GPU_DESCRIPTOR_HANDLE samplerGpu = {};
    };

    struct PipelineGraphicsVB
    {
        uint32_t stride;
        uint32_t slot;
    }; // per-stream stride for IASetVertexBuffers

    struct PipelineD3D12
    {
        DeviceD3D12*                    device = nullptr;
        ComPtr<ID3D12PipelineState>     pso;
        ID3D12RootSignature*            rootSig  = nullptr; // borrowed from the layout
        D3D12_PRIMITIVE_TOPOLOGY        topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        std::vector<PipelineGraphicsVB> vbStrides; // for the draw-time vertex-buffer binding
        bool                            isCompute      = false;
        bool                            isMesh         = false; // mesh-shader pipeline (no IA topology)
        bool                            isRt           = false; // ray-tracing state object (DXR)
        bool                            stencilEnabled = false; // OMSetStencilRef on bind
        uint32_t                  stencilRef = 0; // VRI carries the ref in stencil state; D3D12 sets it dynamically
        ComPtr<ID3D12StateObject> stateObject;    // DXR pipeline
        ComPtr<ID3D12StateObjectProperties> stateProps; // for GetShaderIdentifier
        std::vector<std::wstring>           groupNames; // per VRI group -> export/hit-group name
    };

    // A DXR acceleration structure: backing result buffer + build scratch.
    struct AccelerationStructureD3D12
    {
        DeviceD3D12*                                 device = nullptr;
        ComPtr<ID3D12Resource>                       result;  // the AS (state RAYTRACING_ACCELERATION_STRUCTURE)
        ComPtr<ID3D12Resource>                       scratch; // build scratch (ALLOW_UNORDERED_ACCESS)
        D3D12_GPU_VIRTUAL_ADDRESS                    address = 0;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    };
    inline VriAccelerationStructure* ToHandle(AccelerationStructureD3D12* a)
    {
        return reinterpret_cast<VriAccelerationStructure*>(a);
    }

    // A DXR opacity micromap array: result buffer + build scratch (built via the
    // acceleration-structure build path with type OPACITY_MICROMAP_ARRAY).
    struct MicromapD3D12
    {
        DeviceD3D12*                             device = nullptr;
        ComPtr<ID3D12Resource>                   result;
        ComPtr<ID3D12Resource>                   scratch;
        D3D12_GPU_VIRTUAL_ADDRESS                address = 0;
        D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT format  = D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE;
        uint32_t                                 subdivisionLevel = 0;
        uint32_t                                 triangleCount    = 0;
    };
    inline VriMicromap* ToHandle(MicromapD3D12* m) { return reinterpret_cast<VriMicromap*>(m); }

    inline VriPipelineLayout* ToHandle(PipelineLayoutD3D12* p) { return reinterpret_cast<VriPipelineLayout*>(p); }
    inline VriPipeline*       ToHandle(PipelineD3D12* p) { return reinterpret_cast<VriPipeline*>(p); }
    inline VriDescriptorPool* ToHandle(DescriptorPoolD3D12* p) { return reinterpret_cast<VriDescriptorPool*>(p); }
    inline VriDescriptorSet*  ToHandle(DescriptorSetD3D12* s) { return reinterpret_cast<VriDescriptorSet*>(s); }

    inline VriQueue*            ToHandle(QueueD3D12* q) { return reinterpret_cast<VriQueue*>(q); }
    inline VriBuffer*           ToHandle(BufferD3D12* b) { return reinterpret_cast<VriBuffer*>(b); }
    inline VriTexture*          ToHandle(TextureD3D12* t) { return reinterpret_cast<VriTexture*>(t); }
    inline VriDescriptor*       ToHandle(DescriptorD3D12* d) { return reinterpret_cast<VriDescriptor*>(d); }
    inline VriCommandAllocator* ToHandle(CommandAllocatorD3D12* a) { return reinterpret_cast<VriCommandAllocator*>(a); }
    inline VriCommandBuffer*    ToHandle(CommandBufferD3D12* c) { return reinterpret_cast<VriCommandBuffer*>(c); }
    inline VriFence*            ToHandle(FenceD3D12* f) { return reinterpret_cast<VriFence*>(f); }
    inline VriMemory*           ToHandle(MemoryD3D12* m) { return reinterpret_cast<VriMemory*>(m); }
} // namespace vri::d3d12
