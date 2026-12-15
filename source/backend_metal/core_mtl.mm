// core_mtl.mm - native Metal implementation of VriCoreInterface.
//
// Shaders arrive as SPIR-V (VRI's portable shader IR) and are transpiled to MSL
// at pipeline-creation time via SPIRV-Cross (mirrors the GL backend's SPIRV->GLSL
// path), then compiled with newLibraryWithSource. The descriptor model maps each
// VRI (set, binding) to a fixed Metal argument-table slot recorded on the pipeline
// layout, and bound directly (no Metal argument buffers in the MVP).
//
// Metal's clip space is Y-Up, matching VRI's convention, so viewports need no flip
// (unlike the Vulkan backend). Hazards are auto-tracked within a command buffer, so
// CmdBarrier is a no-op. Manual retain/release (no ARC).

#include "core_mtl.h"
#include "conversions_mtl.h"
#include "device_mtl.h"
#include "objects_mtl.h"
#include "query_mtl.h"

#include "core/resource_desc_checks.h"
#include "core/synchronization.h"
#include "rt_mtl.h" // AccelerationStructureMTL (TLAS -> its referenced BLASes, for residency)

#import <Metal/Metal.h>

#include <spirv_cross/spirv_msl.hpp>

#include <cstring>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vri::mtl
{
    namespace
    {
        inline DeviceMTL*           Dev(VriDevice* h)            { return reinterpret_cast<DeviceMTL*>(h); }
        inline const DeviceMTL*     Dev(const VriDevice* h)      { return reinterpret_cast<const DeviceMTL*>(h); }
        inline QueueMTL*            Q(VriQueue* h)               { return reinterpret_cast<QueueMTL*>(h); }
        inline CommandAllocatorMTL* CA(VriCommandAllocator* h)   { return reinterpret_cast<CommandAllocatorMTL*>(h); }
        inline CommandBufferMTL*    CB(VriCommandBuffer* h)      { return reinterpret_cast<CommandBufferMTL*>(h); }
        inline BufferMTL*           Buf(VriBuffer* h)            { return reinterpret_cast<BufferMTL*>(h); }
        inline TextureMTL*          Tex(VriTexture* h)           { return reinterpret_cast<TextureMTL*>(h); }
        inline DescriptorMTL*       Desc(VriDescriptor* h)       { return reinterpret_cast<DescriptorMTL*>(h); }
        inline const DescriptorMTL* Desc(const VriDescriptor* h) { return reinterpret_cast<const DescriptorMTL*>(h); }
        inline PipelineLayoutMTL*   PL(VriPipelineLayout* h)     { return reinterpret_cast<PipelineLayoutMTL*>(h); }
        inline const PipelineLayoutMTL* PLc(const VriPipelineLayout* h) { return reinterpret_cast<const PipelineLayoutMTL*>(h); }
        inline PipelineMTL*         Pipe(VriPipeline* h)         { return reinterpret_cast<PipelineMTL*>(h); }
        inline FenceMTL*            Fen(VriFence* h)             { return reinterpret_cast<FenceMTL*>(h); }
        inline DescriptorPoolMTL*   DPool(VriDescriptorPool* h)  { return reinterpret_cast<DescriptorPoolMTL*>(h); }
        inline DescriptorSetMTL*    DSet(VriDescriptorSet* h)    { return reinterpret_cast<DescriptorSetMTL*>(h); }
        inline MemoryMTL*           Mem(VriMemory* h)            { return reinterpret_cast<MemoryMTL*>(h); }
        inline PipelineCacheMTL*    PCache(VriPipelineCache* h)  { return reinterpret_cast<PipelineCacheMTL*>(h); }

        inline bool IsBufferType(VriDescriptorType t)
        {
            return t == VriDescriptorType_ConstantBuffer || t == VriDescriptorType_StorageBuffer ||
                   t == VriDescriptorType_StructuredBuffer;
        }
        inline bool IsTextureType(VriDescriptorType t)
        {
            return t == VriDescriptorType_Texture || t == VriDescriptorType_StorageTexture;
        }

        // Shared listener for CPU-side timeline waits (MTLSharedEvent has no direct
        // blocking wait); created once, lives for the process.

        spv::ExecutionModel ToSpvModel(VriShaderStageBits stage)
        {
            switch (stage)
            {
                case VriShaderStage_Vertex:   return spv::ExecutionModelVertex;
                case VriShaderStage_Fragment: return spv::ExecutionModelFragment;
                case VriShaderStage_Compute:  return spv::ExecutionModelGLCompute;
                case VriShaderStage_Mesh:     return spv::ExecutionModelMeshEXT;
                case VriShaderStage_Task:     return spv::ExecutionModelTaskEXT;
                default:                      return spv::ExecutionModelVertex;
            }
        }

        MTLResourceOptions StorageOptions(VriMemoryLocation loc)
        {
            // Apple Silicon is unified memory: Shared is host-visible AND GPU-local, so it
            // covers every host-visible location. Device-only resources use Private.
            return loc == VriMemoryLocation_Device ? MTLResourceStorageModePrivate
                                                   : MTLResourceStorageModeShared;
        }

        // ---- SPIR-V -> MSL -------------------------------------------------
        struct MslResult
        {
            std::string source;
            std::string entry;     // cleansed MSL function name (e.g. "main0")
            MTLSize     localSize = {1, 1, 1};
            bool        ok = false;
            bool        needsBufferSizes = false;
        };

        // view_mask_buffer_index for SPIRV-Cross multiview: a buffer at this slot carries the view
        // mask so the shader derives gl_ViewIndex from [[amplification_id]] (see CmdSetPipeline).
        static constexpr uint32_t kMtlViewMaskBufferIndex = 24;

        // SPIRV-Cross keeps a function's OpName, and its own list of illegal MSL function names
        // (CompilerMSL::get_illegal_func_names) omits most Metal Standard Library functions.
        // Slang can emit a core-library helper such as isfinite as a real SPIR-V function
        // named after it; the resulting user overload has the same signature as the Metal
        // built-in and every call becomes ambiguous. Rename such functions before compiling.
        void RenameMslBuiltinCollisions(spirv_cross::CompilerMSL& comp, const uint32_t* words, size_t wordCount,
                                        uint32_t entryFunction)
        {
            static const std::unordered_set<std::string> kMslBuiltins = {
                // Relational
                "all", "any", "isfinite", "isinf", "isnan", "isnormal", "isordered", "isunordered", "select",
                "signbit",
                // Common
                "clamp", "mix", "saturate", "sign", "smoothstep", "step",
                // Math
                "abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "ceil", "copysign", "cos",
                "cosh", "cospi", "exp", "exp10", "exp2", "fabs", "fdim", "floor", "fma", "fmax", "fmin",
                "fract", "frexp", "ilogb", "ldexp", "log", "log10", "log2", "max", "min", "modf", "pow",
                "powr", "rint", "round", "rsqrt", "sin", "sincos", "sinh", "sinpi", "sqrt", "tan", "tanh",
                "tanpi", "trunc",
                // Geometric
                "cross", "distance", "distance_squared", "dot", "faceforward", "length", "length_squared",
                "normalize", "reflect", "refract",
                // Integer
                "absdiff", "addsat", "clz", "ctz", "extract_bits", "hadd", "insert_bits", "mad24", "madhi",
                "madsat", "mul24", "mulhi", "popcount", "reverse_bits", "rhadd", "rotate", "subsat",
                // Derivatives
                "dfdx", "dfdy", "fwidth",
                // Packing
                "pack_float_to_snorm2x16", "pack_float_to_unorm2x16", "pack_half_to_snorm2x16",
                "pack_half_to_unorm2x16", "unpack_snorm2x16_to_float", "unpack_snorm2x16_to_half",
                "unpack_unorm2x16_to_float", "unpack_unorm2x16_to_half", "as_type",
            };
            constexpr size_t kHeaderWords = 5;
            for (size_t i = kHeaderWords; i < wordCount;)
            {
                const uint32_t count = words[i] >> 16;
                const uint32_t opcode = words[i] & 0xffffu;
                if (count == 0 || i + count > wordCount) return;
                if (opcode == spv::OpFunction && count >= 3)
                {
                    const uint32_t id = words[i + 2];
                    if (id != entryFunction)
                    {
                        const std::string& name = comp.get_name(id);
                        if (kMslBuiltins.count(name))
                            comp.set_name(id, name + "_vri");
                    }
                }
                i += count;
            }
        }

        MslResult SpirvToMsl(const DeviceMTL* d, const PipelineLayoutMTL* layout, const VriShaderDesc& sh,
                             spv::ExecutionModel model, uint32_t viewMask = 0)
        {
            MslResult r;
            const uint32_t* words = static_cast<const uint32_t*>(sh.bytecode);
            const size_t wordCount = sh.bytecodeSize / 4;
            const char* entry = sh.entryPointName ? sh.entryPointName : "main";
            try
            {
                spirv_cross::CompilerMSL comp(words, wordCount);
                spirv_cross::CompilerMSL::Options o = comp.get_msl_options();
                o.platform = spirv_cross::CompilerMSL::Options::macOS;
                // MSL 3.1 emits native texture atomics. Older targets require an extra
                // linear-buffer alias which is not part of VRI's texture descriptor.
                o.set_msl_version(3, 1);
                if (layout) o.buffer_size_buffer_index = layout->bufferSizeBufferIndex;
                // Resources bind directly to the argument tables unless the layout has a set that
                // cannot be expressed that way (see SetNeedsArgumentBuffer). Turning argument
                // buffers on changes the generated MSL for the whole module, so it stays off for
                // every layout that does not need it - those keep byte-identical MSL.
                o.argument_buffers = layout && layout->hasArgBufferSet;
                if (o.argument_buffers)
                {
                    // Tier 2 is what lifts the per-stage resource ceiling and allows dynamic
                    // indexing of an argument-buffer array; it is a precondition of granting
                    // VriFeature_Bindless on Metal (see DeviceMTL::FillDeviceDesc).
                    o.argument_buffers_tier = spirv_cross::CompilerMSL::Options::ArgumentBuffersTier::Tier2;
                    // Emit every declared resource, not just the ones this stage happens to use.
                    // Without it SPIRV-Cross drops unused members and renumbers the rest, so the
                    // vertex and fragment stages would disagree on where [[id(n)]] n lives while
                    // both read the same buffer. Combined with the explicit id pinning below this
                    // gives one stage-independent layout per set.
                    o.force_active_argument_buffer_resources = true;
                }
                if (viewMask) // multiview (single-pass stereo): gl_ViewIndex via vertex amplification
                {
                    o.multiview                  = true;
                    o.multiview_layered_rendering = true; // write [[render_target_array_index]] per view
                    o.view_mask_buffer_index      = kMtlViewMaskBufferIndex;
                }
                comp.set_msl_options(o);
                comp.set_entry_point(entry, model);
                RenameMslBuiltinCollisions(comp, words, wordCount, comp.get_entry_point(entry, model).self);

                // Pin every (set, binding) used by this stage to the Metal slot the
                // pipeline layout assigned, so binding at draw time matches the shader.
                if (layout)
                {
                    const VriShaderStageFlags stageBit =
                        model == spv::ExecutionModelVertex     ? VriShaderStage_Vertex :
                        model == spv::ExecutionModelFragment   ? VriShaderStage_Fragment :
                        model == spv::ExecutionModelMeshEXT    ? VriShaderStage_Mesh :
                        model == spv::ExecutionModelTaskEXT    ? VriShaderStage_Task :
                                                                 VriShaderStage_Compute;
                    for (uint32_t set = 0; set < layout->setBindings.size(); ++set)
                    {
                        const bool argBuffer = layout->IsArgBuffer(set);
                        // Sets that stay on the direct path must be marked discrete, or enabling
                        // argument buffers for one set would sweep all of them into argument
                        // buffers and invalidate their argument-table slots.
                        if (o.argument_buffers && !argBuffer)
                            comp.add_discrete_descriptor_set(set);
                        for (const BindingMTL& b : layout->setBindings[set])
                        {
                            // An argument-buffer set is pinned for every stage that shares the
                            // buffer, including stages that never read a given member: the layout
                            // has to match across stages, not just cover what each stage uses.
                            if (!argBuffer && !(b.stages & stageBit))
                                continue;
                            spirv_cross::MSLResourceBinding rb = {};
                            rb.stage = model;
                            rb.desc_set = set;
                            rb.binding = b.baseRegister;
                            rb.count = b.count;
                            // Direct: the argument-table slot. Argument buffer: the [[id(n)]].
                            // Acceleration structures bind to the Metal buffer argument table.
                            if (IsBufferType(b.type) || b.type == VriDescriptorType_AccelerationStructure) rb.msl_buffer = b.mslIndex;
                            else if (IsTextureType(b.type)) rb.msl_texture = b.mslIndex;
                            else                        rb.msl_sampler = b.mslIndex;
                            comp.add_msl_resource_binding(rb);
                        }
                        // Pin the argument buffer's own MTLBuffer slot, so CmdSetDescriptorSet
                        // knows where to bind it without reflecting the compiled function.
                        if (argBuffer)
                        {
                            spirv_cross::MSLResourceBinding ab = {};
                            ab.stage = model;
                            ab.desc_set = set;
                            ab.binding = spirv_cross::kArgumentBufferBinding;
                            ab.msl_buffer = layout->setLayouts[set].argBufferSlot;
                            comp.add_msl_resource_binding(ab);
                            // Pin the hidden length-table pointer after the declared descriptors.
                            ab.binding = spirv_cross::kBufferSizeBufferBinding;
                            ab.msl_buffer = layout->setLayouts[set].argEntryNum - 1;
                            comp.add_msl_resource_binding(ab);
                        }
                    }
                    // Reuse the complete stage mapping, including task/object and mesh shaders.
                    // Otherwise their push block is auto-assigned to buffer(0), colliding with frame data.
                    if (layout->hasPush && (layout->pushStages & stageBit))
                    {
                        spirv_cross::MSLResourceBinding rb = {};
                        rb.stage = model;
                        rb.desc_set = spirv_cross::ResourceBindingPushConstantDescriptorSet;
                        rb.binding = spirv_cross::ResourceBindingPushConstantBinding;
                        rb.msl_buffer = layout->pushBufferIndex;
                        comp.add_msl_resource_binding(rb);
                    }
                }

                r.source = comp.compile();
                r.needsBufferSizes = comp.needs_buffer_size_buffer();
                if (r.needsBufferSizes && (!layout || layout->bufferSizeBufferIndex >= kMaxMtlBuffers))
                    throw std::runtime_error("no free Metal buffer slot for buffer-length queries");
                r.entry = comp.get_cleansed_entry_point_name(entry, model);
                // Compute, mesh and task stages all carry a fixed threadgroup (LocalSize).
                if (model == spv::ExecutionModelGLCompute || model == spv::ExecutionModelMeshEXT ||
                    model == spv::ExecutionModelTaskEXT)
                {
                    r.localSize.width  = comp.get_execution_mode_argument(spv::ExecutionModeLocalSize, 0);
                    r.localSize.height = comp.get_execution_mode_argument(spv::ExecutionModeLocalSize, 1);
                    r.localSize.depth  = comp.get_execution_mode_argument(spv::ExecutionModeLocalSize, 2);
                    if (r.localSize.width == 0)  r.localSize.width = 1;
                    if (r.localSize.height == 0) r.localSize.height = 1;
                    if (r.localSize.depth == 0)  r.localSize.depth = 1;
                }
                if (std::getenv("VRI_DUMP_MSL"))
                    std::fprintf(stderr, "=== VRI MSL model=%d entry=%s ===\n%s\n",
                                 static_cast<int>(model), r.entry.c_str(), r.source.c_str());
                r.ok = true;
            }
            catch (const std::exception& e)
            {
                std::string msg = "SPIRV-Cross MSL transpile failed: ";
                msg += e.what();
                d->ReportError(msg.c_str());
            }
            return r;
        }

        // Compile MSL source and fetch a function. Returns nil on failure (diagnosed).
        id<MTLFunction> MakeFunction(const DeviceMTL* d, const MslResult& msl)
        {
            @autoreleasepool
            {
                if (!msl.ok)
                    return nil;
                NSError* err = nil;
                NSString* src = [NSString stringWithUTF8String:msl.source.c_str()];
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.languageVersion = MTLLanguageVersion3_1;
                id<MTLLibrary> lib = [d->Device() newLibraryWithSource:src options:opts error:&err];
                [opts release];
                if (!lib)
                {
                    std::string m = "newLibraryWithSource failed: ";
                    m += err ? [[err localizedDescription] UTF8String] : "unknown";
                    d->ReportError(m.c_str());
                    return nil;
                }
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:msl.entry.c_str()]];
                [lib release];
                if (!fn)
                    d->ReportError("newFunctionWithName: entry not found in compiled MSL");
                return fn; // +1 owned by caller
            }
        }

        // ---- encoder lifecycle (one Metal encoder open at a time) -----------
        void ApplyBindings(CommandBufferMTL* c);
        void EndAux(CommandBufferMTL* c)
        {
            if (c->blitEnc)    { [c->blitEnc endEncoding];    [c->blitEnc release];    c->blitEnc = nil; }
            if (c->computeEnc) { [c->computeEnc endEncoding]; [c->computeEnc release]; c->computeEnc = nil; }
        }
        void EnsureBlit(CommandBufferMTL* c)
        {
            @autoreleasepool
            {
                if (c->computeEnc) { [c->computeEnc endEncoding]; [c->computeEnc release]; c->computeEnc = nil; }
                if (!c->blitEnc)
                {
                    MTLBlitPassDescriptor* desc = [MTLBlitPassDescriptor blitPassDescriptor];
                    AttachTimestampSamples(c, desc);
                    c->blitEnc = [[c->cmd blitCommandEncoderWithDescriptor:desc] retain];
                }
            }
        }
        void EnsureCompute(CommandBufferMTL* c)
        {
            @autoreleasepool
            {
                if (c->blitEnc) { [c->blitEnc endEncoding]; [c->blitEnc release]; c->blitEnc = nil; }
                if (!c->computeEnc)
                {
                    MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
                    AttachTimestampSamples(c, desc);
                    c->computeEnc = [[c->cmd computeCommandEncoderWithDescriptor:desc] retain];
                    c->residentTlas.clear();
                    if (c->boundPipeline && c->boundPipeline->isCompute)
                    {
                        [c->computeEnc setComputePipelineState:c->boundPipeline->compute];
                        ApplyBindings(c);
                    }
                }
            }
        }
        void ApplyRenderPipeline(CommandBufferMTL* c); // applies boundPipeline to the live render encoder

        // ---- queries -------------------------------------------------------
        const VriDeviceDesc* VRI_CALL GetDeviceDesc(const VriDevice* device) { return &Dev(device)->Desc(); }

        VriFormatSupportFlags VRI_CALL GetFormatSupport(const VriDevice* device, VriFormat format)
        {
            // Apple GPUs sample ETC2 and ASTC; the Intel and AMD GPUs of older Macs have neither.
            if (format == VriFormat_ETC2_RGBA8_UNORM || format == VriFormat_ASTC_4x4_UNORM ||
                format == VriFormat_ETC2_RGBA8_SRGB || format == VriFormat_ASTC_4x4_SRGB)
                return [Dev(device)->Device() supportsFamily:MTLGPUFamilyApple2] ? VriFormatSupport_Texture :
                                                                                   VriFormatSupport_None;
            // BC formats are sampled only: no render target, blending, storage or vertex data.
            if (TextureBlockSize(format) == 4)
                return ToMtlFormat(format) != MTLPixelFormatInvalid ? VriFormatSupport_Texture : VriFormatSupport_None;
            if (ToMtlFormat(format) == MTLPixelFormatInvalid && ToMtlVertexFormat(format) == MTLVertexFormatInvalid)
                return VriFormatSupport_None;
            VriFormatSupportFlags r = VriFormatSupport_VertexBuffer;
            if (ToMtlFormat(format) != MTLPixelFormatInvalid)
            {
                r |= VriFormatSupport_Texture;
                if (FormatHasDepth(format) || FormatHasStencil(format))
                    r |= VriFormatSupport_DepthStencil;
                else
                    r |= VriFormatSupport_ColorAttachment | VriFormatSupport_Blend | VriFormatSupport_StorageTexture;
            }
            return r;
        }

        VriResult VRI_CALL GetQueue(VriDevice* device, VriQueueType type, uint32_t, VriQueue** outQueue)
        {
            if (type >= VriQueueType_Count)
                return VriResult_InvalidArgument;
            *outQueue = ToHandle(Dev(device)->GetQueue(type));
            return VriResult_Success;
        }
        // Apple GPUs use unified memory; report the working-set budget + current allocation.
        VriResult VRI_CALL GetVideoMemoryInfo(const VriDevice* device, VriMemoryLocation location, VriVideoMemoryInfo* out)
        {
            if (!out)
                return VriResult_InvalidArgument;
            if (location != VriMemoryLocation_Device && location != VriMemoryLocation_DeviceUpload)
                return VriResult_Unsupported;
            id<MTLDevice> dev = Dev(device)->Device();
            out->budget       = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
            out->usage        = static_cast<uint64_t>([dev currentAllocatedSize]);
            return VriResult_Success;
        }

        // ---- command allocation / lifecycle --------------------------------
        VriResult VRI_CALL CreateCommandAllocator(VriDevice* device, VriQueueType type, VriCommandAllocator** out)
        {
            *out = ToHandle(new CommandAllocatorMTL{Dev(device), type});
            return VriResult_Success;
        }
        void VRI_CALL ResetCommandAllocator(VriCommandAllocator*) {}
        void VRI_CALL DestroyCommandAllocator(VriCommandAllocator* allocator)
        {
            auto* a = CA(allocator);
            for (auto* c : a->commands)
            {
                EndAux(c);
                if (c->renderEnc) { [c->renderEnc endEncoding]; [c->renderEnc release]; }
                if (c->cmd) [c->cmd release];
                if (c->visBuffer) [c->visBuffer release];
                DestroyTimestampSamples(c);
                delete c;
            }
            delete a;
        }

        VriResult VRI_CALL CreateCommandBuffer(VriCommandAllocator* allocator, VriCommandBuffer** out)
        {
            CommandAllocatorMTL* a = CA(allocator);
            CommandBufferMTL* c = new CommandBufferMTL{};
            c->device = a->device;
            // Allocate against the queue for the allocator's type, so a Compute allocator's command
            // buffers run on the async compute queue (and signal/wait events stay in queue order).
            c->queue = a->device->GetQueue(a->type)->queue;
            a->commands.push_back(c);
            *out = ToHandle(c);
            return VriResult_Success;
        }

        VriResult VRI_CALL BeginCommandBuffer(VriCommandBuffer* cmd)
        {
            // Own native temporaries here: offline callers need not run a Cocoa event loop.
            @autoreleasepool
            {
                CommandBufferMTL* c = CB(cmd);
                c->cmd = [[c->queue commandBuffer] retain];
                c->renderEnc = nil; c->computeEnc = nil; c->blitEnc = nil;
                c->boundLayout = nullptr; c->boundPipeline = nullptr; c->renderPipelineDeferred = false;
                c->boundSets.clear(); c->constants.clear();
                c->indexBuffer = nil; c->indexOffset = 0; c->indexType = MTLIndexTypeUInt16;
                // Query state resets each begin; the visibility buffer (occlusion) is reused across resets.
                c->visNextSlot = 0;
                c->occMarks.clear();
                c->timestampSamples.clear(); c->timestampResolves.clear();
                c->timestampChunk = 0; c->timestampDepth = 0; c->timestampsValid = true;
                for (auto& chunk : c->timestampChunks) chunk.used = 0;
                return c->cmd ? VriResult_Success : VriResult_Failure;
            }
        }

        VriResult VRI_CALL EndCommandBuffer(VriCommandBuffer* cmd)
        {
            EndAux(CB(cmd)); // close any trailing blit/compute encoder
            return VriResult_Success;
        }

        // ---- resources -----------------------------------------------------
        VriResult VRI_CALL CreateBuffer(VriDevice* device, const VriBufferDesc* desc, VriBuffer** out)
        {
            DeviceMTL* d = Dev(device);
            if (core::RejectDesc(*d, core::CheckBufferDesc("CreateBuffer", *desc)))
            {
                *out = nullptr;
                return VriResult_InvalidArgument;
            }
            BufferMTL* b = new BufferMTL{};
            b->device = d;
            b->size = desc->size;
            b->options = StorageOptions(desc->memoryLocation);
            if (desc->memoryLocation == VriMemoryLocation_Undefined)
            {
                b->buffer = nil; // bound later via BindBufferMemory
                b->owned = false;
            }
            else
            {
                b->buffer = [d->Device() newBufferWithLength:desc->size options:b->options];
                if (!b->buffer) { delete b; return VriResult_OutOfMemory; }
                b->owned = true;
            }
            {
                // allocatedSize is Metal's own figure for what the resource cost, so it includes
                // whatever padding the implementation applied - the counterpart of VMA's
                // allocation info and D3D12's GetResourceAllocationInfo.
                VriObjectInfo info = MakeObjectInfo(VriObjectType_Buffer);
                info.memoryBytes   = b->buffer ? (uint64_t)[b->buffer allocatedSize] : 0;
                info.width         = (uint32_t)desc->size;
                d->Objects().Track(ToHandle(b), info);
            }
            *out = ToHandle(b);
            return VriResult_Success;
        }

        void VRI_CALL DestroyBuffer(VriBuffer* buffer)
        {
            if (!buffer) return;
            BufferMTL* b = Buf(buffer);
            b->device->Objects().Untrack(buffer);
            if (b->owned && b->buffer) [b->buffer release];
            delete b;
        }

        void* VRI_CALL MapBuffer(VriBuffer* buffer, uint64_t offset, uint64_t)
        {
            BufferMTL* b = Buf(buffer);
            if (!b->buffer || [b->buffer storageMode] == MTLStorageModePrivate)
                return nullptr; // GPU-only memory is not host-mappable
            return static_cast<uint8_t*>([b->buffer contents]) + offset;
        }

        void VRI_CALL UnmapBuffer(VriBuffer*) {} // Shared storage is coherent on Apple Silicon

        VriResult VRI_CALL MapBufferAsync(VriBuffer*              buffer,
                                          uint64_t                offset,
                                          uint64_t                size,
                                          VriBufferMappedCallback callback,
                                          void*                   userData)
        {
            return core::MapBufferNow(MapBuffer, buffer, offset, size, callback, userData);
        }

        uint64_t VRI_CALL GetBufferDeviceAddress(const VriBuffer* buffer)
        {
            const BufferMTL* b = reinterpret_cast<const BufferMTL*>(buffer);
            return (b && b->buffer) ? [b->buffer gpuAddress] : 0;
        }

        MTLTextureDescriptor* BuildTextureDescriptor(const VriTextureDesc* desc)
        {
            MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
            const uint32_t sampleNum = desc->sampleNum;
            const uint32_t layerNum = desc->layerNum;
            const bool is3D = desc->type == VriTextureType_3D;
            const bool isArray = desc->type == VriTextureType_1DArray || desc->type == VriTextureType_2DArray;
            // The type alone picks the Metal type: CheckTextureDesc refuses a 1D or 2D texture of more than one layer.
            td.textureType = ToMtlTextureType(desc->type, sampleNum);
            td.pixelFormat = ToMtlFormat(desc->format);
            td.width = desc->width;
            td.height = desc->height;
            td.depth = is3D ? desc->depth : 1;
            td.mipmapLevelCount = desc->mipNum;
            td.sampleCount = sampleNum;
            if (desc->type == VriTextureType_CubeArray)
                td.arrayLength = layerNum / 6; // a non-zero multiple of 6 (CheckTextureDesc)
            else if (isArray)
                td.arrayLength = layerNum;

            MTLTextureUsage usage = MTLTextureUsageUnknown;
            if (desc->usage & VriTextureUsage_ShaderResource)         usage |= MTLTextureUsageShaderRead;
            if (desc->usage & VriTextureUsage_ShaderResourceStorage)  usage |= (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
            if (desc->usage & (VriTextureUsage_ColorAttachment | VriTextureUsage_DepthStencilAttachment))
                usage |= MTLTextureUsageRenderTarget;
            // PixelFormatView lets CreateTextureView reinterpret format/type (e.g. cube faces).
            usage |= MTLTextureUsagePixelFormatView;
            td.usage = usage;
            return td; // +1 owned by caller
        }

        VriResult VRI_CALL CreateTexture(VriDevice* device, const VriTextureDesc* desc, VriTexture** out)
        {
            DeviceMTL* d = Dev(device);
            if (core::RejectDesc(*d, core::CheckTextureDesc("CreateTexture", *desc)))
            {
                *out = nullptr;
                return VriResult_InvalidArgument;
            }
            MTLTextureDescriptor* td = BuildTextureDescriptor(desc);
            td.storageMode = MTLStorageModePrivate;

            TextureMTL* t = new TextureMTL{};
            t->device = d;
            t->format = desc->format;
            t->mtlFormat = td.pixelFormat;
            t->type = desc->type;
            t->width = (uint32_t)td.width;
            t->height = (uint32_t)td.height;
            t->depth = (uint32_t)td.depth;
            t->mipNum = (uint32_t)td.mipmapLevelCount;
            t->layerNum = desc->type == VriTextureType_3D ? 1u : desc->layerNum;
            t->sampleNum = (uint32_t)td.sampleCount;
            t->texelSize = TexelSize(desc->format);

            if (desc->memoryLocation == VriMemoryLocation_Undefined)
            {
                t->descriptor = td; // retained; texture created at BindTextureMemory
                t->texture = nil;
                t->owned = false;
            }
            else
            {
                t->texture = [d->Device() newTextureWithDescriptor:td];
                [td release];
                if (!t->texture) { delete t; return VriResult_OutOfMemory; }
                t->owned = true;
            }
            {
                VriObjectInfo info = MakeObjectInfo(VriObjectType_Texture);
                info.memoryBytes   = t->texture ? (uint64_t)[t->texture allocatedSize] : 0;
                info.width         = t->width;
                info.height        = t->height;
                info.depth         = t->depth;
                info.mipNum        = t->mipNum;
                info.layerNum      = t->layerNum;
                info.format        = desc->format;
                d->Objects().Track(ToHandle(t), info);
            }
            *out = ToHandle(t);
            return VriResult_Success;
        }

        void VRI_CALL DestroyTexture(VriTexture* texture)
        {
            if (!texture) return;
            TextureMTL* t = Tex(texture);
            t->device->Objects().Untrack(texture);
            if (t->owned && t->texture) [t->texture release];
            if (t->descriptor) [t->descriptor release];
            delete t;
        }

        // ---- explicit memory (MTLHeap) -------------------------------------
        void VRI_CALL GetBufferMemoryDesc(const VriDevice* device, const VriBufferDesc* desc, VriMemoryLocation location, VriMemoryDesc* o)
        {
            if (!o) return;
            *o = {};
            if (core::RejectDesc(*Dev(device), core::CheckBufferDesc("GetBufferMemoryDesc", *desc))) return;
            MTLSizeAndAlign sa = [Dev(device)->Device() heapBufferSizeAndAlignWithLength:desc->size
                                                                                 options:StorageOptions(location)];
            o->size = sa.size; o->alignment = sa.align; o->location = location;
        }
        void VRI_CALL GetTextureMemoryDesc(const VriDevice* device, const VriTextureDesc* desc, VriMemoryLocation location, VriMemoryDesc* o)
        {
            if (!o) return;
            *o = {};
            if (core::RejectDesc(*Dev(device), core::CheckTextureDesc("GetTextureMemoryDesc", *desc))) return;
            MTLTextureDescriptor* td = BuildTextureDescriptor(desc);
            td.storageMode = location == VriMemoryLocation_Device ? MTLStorageModePrivate : MTLStorageModeShared;
            MTLSizeAndAlign sa = [Dev(device)->Device() heapTextureSizeAndAlignWithDescriptor:td];
            [td release];
            o->size = sa.size; o->alignment = sa.align; o->location = location;
        }
        VriResult VRI_CALL AllocateMemory(VriDevice* device, const VriMemoryDesc* desc, VriMemory** out)
        {
            MTLHeapDescriptor* hd = [[MTLHeapDescriptor alloc] init];
            hd.size = desc->size;
            hd.storageMode = desc->location == VriMemoryLocation_Device ? MTLStorageModePrivate : MTLStorageModeShared;
            hd.type = MTLHeapTypeAutomatic;
            id<MTLHeap> heap = [Dev(device)->Device() newHeapWithDescriptor:hd];
            [hd release];
            if (!heap) return VriResult_OutOfMemory;
            *out = ToHandle(new MemoryMTL{Dev(device), heap, desc->size, desc->location});
            return VriResult_Success;
        }
        void VRI_CALL FreeMemory(VriMemory* memory)
        {
            if (!memory) return;
            MemoryMTL* m = Mem(memory);
            if (m->heap) [m->heap release];
            delete m;
        }
        VriResult VRI_CALL BindBufferMemory(VriDevice*, VriBuffer* buffer, VriMemory* memory, uint64_t)
        {
            BufferMTL* b = Buf(buffer);
            MemoryMTL* m = Mem(memory);
            const MTLResourceOptions opt = m->location == VriMemoryLocation_Device ? MTLResourceStorageModePrivate
                                                                                   : MTLResourceStorageModeShared;
            b->buffer = [m->heap newBufferWithLength:(b->size ? b->size : 1) options:opt];
            if (!b->buffer) return VriResult_OutOfMemory;
            b->owned = true;
            return VriResult_Success;
        }
        VriResult VRI_CALL BindTextureMemory(VriDevice*, VriTexture* texture, VriMemory* memory, uint64_t)
        {
            TextureMTL* t = Tex(texture);
            MemoryMTL* m = Mem(memory);
            if (!t->descriptor) return VriResult_InvalidArgument;
            t->descriptor.storageMode = m->location == VriMemoryLocation_Device ? MTLStorageModePrivate : MTLStorageModeShared;
            t->texture = [m->heap newTextureWithDescriptor:t->descriptor];
            if (!t->texture) return VriResult_OutOfMemory;
            t->owned = true;
            return VriResult_Success;
        }

        // ---- views & samplers ----------------------------------------------
        VriResult VRI_CALL CreateBufferView(VriDevice* device, const VriBufferViewDesc* desc, VriDescriptor** out)
        {
            DescriptorMTL* v = new DescriptorMTL{};
            v->kind = DescriptorMTL::Kind::Buffer;
            v->device = Dev(device);
            v->buffer = Buf(desc->buffer)->buffer;
            v->bufferOffset = desc->offset;
            const uint64_t length = [v->buffer length];
            if (desc->offset > length || desc->size > length - desc->offset)
            {
                delete v;
                return VriResult_InvalidArgument;
            }
            v->bufferRange = desc->size ? desc->size : length - desc->offset;
            // SPIRV-Cross's length-table ABI uses 32-bit byte sizes.
            if (v->bufferRange > UINT32_MAX)
            {
                Dev(device)->ReportError("Metal buffer views larger than UINT32_MAX bytes are unsupported");
                delete v;
                return VriResult_Unsupported;
            }
            *out = ToHandle(v);
            return VriResult_Success;
        }

        VriResult VRI_CALL CreateTextureView(VriDevice* device, const VriTextureViewDesc* desc, VriDescriptor** out)
        {
            TextureMTL* t = Tex(desc->texture);
            const MTLPixelFormat fmt = desc->format == VriFormat_Unknown ? t->mtlFormat : ToMtlFormat(desc->format);
            MTLTextureType vt = ToMtlViewType(desc->viewType);
            // A view of an MSAA texture must keep the multisample type (a 2D view of a
            // 2DMultisample texture is rejected by Metal) - the view dims carry no sample count.
            if (t->sampleNum > 1 && vt == MTLTextureType2D)
                vt = MTLTextureType2DMultisample;
            const uint32_t mipNum = desc->mipNum ? desc->mipNum : (t->mipNum - desc->baseMip);
            const uint32_t layerNum = desc->layerNum ? desc->layerNum : (t->layerNum - desc->baseLayer);

            DescriptorMTL* v = new DescriptorMTL{};
            v->kind = DescriptorMTL::Kind::Texture;
            v->device = Dev(device);
            // A full-range, same-format/type view can reuse the base texture (cheaper, and
            // avoids a needless view object); otherwise create a reinterpreting view.
            const bool full = fmt == t->mtlFormat && vt == [t->texture textureType] &&
                              desc->baseMip == 0 && mipNum == t->mipNum &&
                              desc->baseLayer == 0 && layerNum == t->layerNum;
            if (full)
            {
                v->texture = t->texture;
                v->ownsTexture = false;
            }
            else
            {
                v->texture = [t->texture newTextureViewWithPixelFormat:fmt
                                                           textureType:vt
                                                                levels:NSMakeRange(desc->baseMip, mipNum)
                                                                slices:NSMakeRange(desc->baseLayer, layerNum)];
                v->ownsTexture = true;
                if (!v->texture) { delete v; return VriResult_Failure; }
            }
            *out = ToHandle(v);
            return VriResult_Success;
        }

        VriResult VRI_CALL CreateSampler(VriDevice* device, const VriSamplerDesc* desc, VriDescriptor** out)
        {
            MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
            sd.minFilter = ToMtlFilter(desc->minFilter);
            sd.magFilter = ToMtlFilter(desc->magFilter);
            sd.mipFilter = ToMtlMipFilter(desc->mipmapMode);
            sd.sAddressMode = ToMtlAddress(desc->addressModeU);
            sd.tAddressMode = ToMtlAddress(desc->addressModeV);
            sd.rAddressMode = ToMtlAddress(desc->addressModeW);
            sd.lodMinClamp = desc->minLod;
            sd.lodMaxClamp = desc->maxLod <= 0.0f ? FLT_MAX : desc->maxLod;
            sd.maxAnisotropy = desc->anisotropyEnable && desc->maxAnisotropy >= 1.0f ? (NSUInteger)desc->maxAnisotropy : 1;
            sd.borderColor = ToMtlBorderColor(desc->borderColor);
            if (desc->compareEnable)
                sd.compareFunction = ToMtlCompare(desc->compareOp);
            // Required for the sampler to have a usable gpuResourceID, i.e. to be referenceable
            // from an argument buffer. A sampler's descriptor set is not known at creation time,
            // so this is on unconditionally; it does not change how the sampler filters.
            sd.supportArgumentBuffers = YES;

            id<MTLSamplerState> sampler = [Dev(device)->Device() newSamplerStateWithDescriptor:sd];
            [sd release];
            if (!sampler) return VriResult_Failure;

            DescriptorMTL* v = new DescriptorMTL{};
            v->kind = DescriptorMTL::Kind::Sampler;
            v->device = Dev(device);
            v->sampler = sampler; // +1 owned
            *out = ToHandle(v);
            return VriResult_Success;
        }

        void VRI_CALL DestroyDescriptor(VriDescriptor* descriptor)
        {
            if (!descriptor) return;
            DescriptorMTL* v = Desc(descriptor);
            if (v->ownsTexture && v->texture) [v->texture release];
            if (v->sampler) [v->sampler release];
            delete v;
        }

        // ---- pipeline layout & pipelines -----------------------------------

        // Does this set have to go through an argument buffer? Two independent reasons:
        //
        //   1. It declares bindless intent (VariableSized / PartiallyBound). The caller is
        //      telling us the array is indexed dynamically and may be sparsely populated.
        //   2. It does not fit what is left of the direct argument table. Metal binds at most
        //      128 textures and 16 samplers per stage and those tables are flat across ALL
        //      sets, so the test is against the running totals, not this set alone: a fixed
        //      `Texture2D uTex[160]` material table overflows on its own, and four 40-texture
        //      sets overflow together even though each one fits.
        //
        // Reason 2 is why the ceiling stops being a constant: a layout that outgrows direct
        // binding is promoted instead of being rejected (or, worse, silently truncated).
        bool SetNeedsArgumentBuffer(const VriDescriptorSetDesc& set, uint32_t usedTextures, uint32_t usedSamplers)
        {
            uint32_t textures = 0, samplers = 0;
            for (uint32_t r = 0; r < set.rangeNum; ++r)
            {
                const VriDescriptorRangeDesc& range = set.ranges[r];
                if (range.flags & (VriDescriptorRange_VariableSized | VriDescriptorRange_PartiallyBound))
                    return true;
                const uint32_t count = range.descriptorNum ? range.descriptorNum : 1;
                if (IsTextureType(range.descriptorType))                 textures += count;
                else if (range.descriptorType == VriDescriptorType_Sampler) samplers += count;
            }
            return usedTextures + textures > kMaxMtlDirectTextures ||
                   usedSamplers + samplers > kMaxMtlDirectSamplers;
        }

        VriResult VRI_CALL CreatePipelineLayout(VriDevice* device, const VriPipelineLayoutDesc* desc, VriPipelineLayout** out)
        {
            PipelineLayoutMTL* layout = new PipelineLayoutMTL{};
            layout->device = Dev(device);
            // Assign Metal argument-table slots: separate counters per resource class,
            // flat across all sets (Metal tables are flat per stage). Push constants take
            // the next buffer slot after all descriptor buffers.
            //
            // A set promoted to the argument-buffer path consumes exactly ONE buffer slot (the
            // argument buffer itself) and none of the texture/sampler tables; its contents are
            // numbered in a per-set [[id(n)]] namespace instead. Layouts with no promoted set
            // assign exactly the slots they always did, so their MSL is unchanged.
            const bool bindlessOk = Dev(device)->Desc().hasBindless != VRI_FALSE;
            uint32_t bufferCounter = 0, textureCounter = 0, samplerCounter = 0;
            layout->setBindings.resize(desc->descriptorSetNum);
            layout->setLayouts.resize(desc->descriptorSetNum);
            for (uint32_t s = 0; s < desc->descriptorSetNum; ++s)
            {
                const VriDescriptorSetDesc& set = desc->descriptorSets[s];
                const uint32_t setIdx = set.registerSpace < desc->descriptorSetNum ? set.registerSpace : s;
                std::vector<BindingMTL>& dst = layout->setBindings[setIdx];
                SetLayoutMTL& sl = layout->setLayouts[setIdx];

                // Without argument-buffer support the set stays direct and overflows loudly at
                // pipeline creation rather than silently dropping descriptors (see below).
                const bool argBuffer = bindlessOk && SetNeedsArgumentBuffer(set, textureCounter, samplerCounter);
                if (argBuffer)
                {
                    sl.model = SetBindingModel::ArgumentBuffer;
                    sl.argBufferSlot = bufferCounter++;
                    layout->hasArgBufferSet = true;
                }

                uint32_t argId = 0; // [[id(n)]] cursor, one namespace per set
                for (uint32_t r = 0; r < set.rangeNum; ++r)
                {
                    const VriDescriptorRangeDesc& range = set.ranges[r];
                    BindingMTL b{};
                    b.baseRegister = range.baseRegister;
                    b.type = range.descriptorType;
                    b.count = range.descriptorNum ? range.descriptorNum : 1;
                    b.stages = range.shaderStages;
                    if (argBuffer)
                    {
                        b.mslIndex = argId;
                        argId += b.count;
                        sl.argStages |= b.stages;
                    }
                    // Acceleration structures occupy a Metal buffer slot (setAccelerationStructure
                    // shares the buffer argument table), so they count with the buffers.
                    else if (IsBufferType(range.descriptorType) || range.descriptorType == VriDescriptorType_AccelerationStructure)
                                                                  { b.mslIndex = bufferCounter;  bufferCounter  += b.count; }
                    else if (IsTextureType(range.descriptorType)) { b.mslIndex = textureCounter; textureCounter += b.count; }
                    else                                          { b.mslIndex = samplerCounter; samplerCounter += b.count; }
                    dst.push_back(b);
                }
                sl.argEntryNum = argId + (argBuffer ? 1 : 0);
            }
            // A direct set that overflows the argument table can only happen when bindless is
            // unavailable (no Metal 3 / Tier 2). Fail loudly: the alternative is a pipeline whose
            // out-of-range textures read as undefined, which looks like a shading bug, not a
            // capability gap. Callers should have consulted VriDeviceDesc::bindlessTextureMaxNum.
            if (textureCounter > kMaxMtlDirectTextures || samplerCounter > kMaxMtlDirectSamplers)
            {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "pipeline layout needs %u textures / %u samplers per stage, over Metal's direct "
                              "argument-table limit of %u / %u, and argument-buffer bindless is unavailable "
                              "on this device",
                              textureCounter, samplerCounter, kMaxMtlDirectTextures, kMaxMtlDirectSamplers);
                Dev(device)->ReportError(msg);
                delete layout;
                return VriResult_Unsupported;
            }
            if (desc->pushConstantNum > 0)
            {
                layout->hasPush = true;
                layout->pushBufferIndex = bufferCounter++;
                layout->pushSize = desc->pushConstants[0].size;
                layout->pushStages = desc->pushConstants[0].shaderStages;
                if (layout->pushStages == 0)
                    layout->pushStages = VriShaderStage_Vertex | VriShaderStage_Fragment | VriShaderStage_Compute;
            }
            // Vertex streams occupy the high slots. The hidden length table follows the
            // descriptor/push slots and must also avoid SPIRV-Cross's multiview slot.
            layout->bufferSizeBufferIndex = bufferCounter == kMtlViewMaskBufferIndex ? bufferCounter + 1 : bufferCounter;
            if (bufferCounter > kMaxMtlBuffers)
            {
                Dev(device)->ReportError("pipeline layout exceeds Metal's buffer argument-table limit");
                delete layout;
                return VriResult_Unsupported;
            }
            *out = ToHandle(layout);
            return VriResult_Success;
        }

        void VRI_CALL DestroyPipelineLayout(VriPipelineLayout* layout) { delete PL(layout); }

        VriResult VRI_CALL CreateGraphicsPipeline(VriDevice* device, const VriGraphicsPipelineDesc* desc, VriPipeline** out)
        {
            @autoreleasepool
            {
                DeviceMTL* d = Dev(device);
                const PipelineLayoutMTL* pl = desc->pipelineLayout ? PLc(desc->pipelineLayout) : nullptr;

                // Multiview (single-pass stereo): viewMask drives vertex amplification + layered output.
                const uint32_t viewMask  = desc->outputMerger.viewMask;
                const uint32_t viewCount = viewMask ? static_cast<uint32_t>(__builtin_popcount(viewMask)) : 0;

                id<MTLFunction> vsFn = nil, fsFn = nil, objFn = nil, meshFn = nil;
                MTLSize objTG = MTLSizeMake(1, 1, 1), meshTG = MTLSizeMake(1, 1, 1);
                bool hasMesh = false;
                VriShaderStageFlags bufferSizeStages = 0;
                auto compile = [&](const VriShaderDesc& shader, spv::ExecutionModel model, uint32_t mask = 0) {
                    MslResult m = SpirvToMsl(d, pl, shader, model, mask);
                    if (m.needsBufferSizes) bufferSizeStages |= shader.stage;
                    return m;
                };
                for (uint32_t i = 0; i < desc->shaderNum; ++i)
                {
                    const VriShaderDesc& s = desc->shaders[i];
                    if (s.stage == VriShaderStage_Vertex)
                        vsFn = MakeFunction(d, compile(s, spv::ExecutionModelVertex, viewMask));
                    else if (s.stage == VriShaderStage_Fragment)
                        fsFn = MakeFunction(d, compile(s, spv::ExecutionModelFragment, viewMask));
                    else if (s.stage == VriShaderStage_Mesh)
                        { MslResult m = compile(s, spv::ExecutionModelMeshEXT); meshFn = MakeFunction(d, m); meshTG = m.localSize; hasMesh = true; }
                    else if (s.stage == VriShaderStage_Task)
                        { MslResult m = compile(s, spv::ExecutionModelTaskEXT); objFn = MakeFunction(d, m); objTG = m.localSize; hasMesh = true; }
                    else if (s.stage == VriShaderStage_Geometry || s.stage == VriShaderStage_TessControl || s.stage == VriShaderStage_TessEval)
                        { if (vsFn) [vsFn release]; if (fsFn) [fsFn release]; return VriResult_Unsupported; }
                }
                if (bufferSizeStages && pl)
                {
                    for (uint32_t i = 0; i < desc->vertexInput.streamNum; ++i)
                    {
                        if (VertexBufferIndex(desc->vertexInput.streams[i].bindingSlot) == pl->bufferSizeBufferIndex)
                        {
                            d->ReportError("Metal buffer-length table collides with a vertex stream");
                            if (vsFn) [vsFn release]; if (fsFn) [fsFn release];
                            if (objFn) [objFn release]; if (meshFn) [meshFn release];
                            return VriResult_Unsupported;
                        }
                    }
                }
                if ((hasMesh && !meshFn) || (!hasMesh && !vsFn))
                { if (vsFn) [vsFn release]; if (fsFn) [fsFn release]; if (objFn) [objFn release]; if (meshFn) [meshFn release]; return VriResult_Failure; }

                // Color/depth attachment state is identical for the classic and mesh pipeline
                // descriptors (both expose colorAttachments + depth/stencilAttachmentPixelFormat).
                auto setupColor = [&](MTLRenderPipelineColorAttachmentDescriptorArray* colors) {
                    for (uint32_t i = 0; i < desc->outputMerger.colorNum; ++i)
                    {
                        const VriColorAttachmentDesc& c = desc->outputMerger.colors[i];
                        MTLRenderPipelineColorAttachmentDescriptor* ca = colors[i];
                        ca.pixelFormat = ToMtlFormat(c.format);
                        ca.writeMask = ToMtlColorWriteMask(c.colorWriteMask);
                        if (c.blend.enable)
                        {
                            ca.blendingEnabled = YES;
                            ca.sourceRGBBlendFactor = ToMtlBlendFactor(c.blend.srcColor);
                            ca.destinationRGBBlendFactor = ToMtlBlendFactor(c.blend.dstColor);
                            ca.rgbBlendOperation = ToMtlBlendOp(c.blend.colorOp);
                            ca.sourceAlphaBlendFactor = ToMtlBlendFactor(c.blend.srcAlpha);
                            ca.destinationAlphaBlendFactor = ToMtlBlendFactor(c.blend.dstAlpha);
                            ca.alphaBlendOperation = ToMtlBlendOp(c.blend.alphaOp);
                        }
                    }
                };
                const MTLPixelFormat depthFmt = desc->outputMerger.depthStencilFormat != VriFormat_Unknown
                                              ? ToMtlFormat(desc->outputMerger.depthStencilFormat) : MTLPixelFormatInvalid;
                const bool hasD = depthFmt != MTLPixelFormatInvalid && FormatHasDepth(desc->outputMerger.depthStencilFormat);
                const bool hasS = depthFmt != MTLPixelFormatInvalid && FormatHasStencil(desc->outputMerger.depthStencilFormat);
                const uint32_t samples = desc->multisample.sampleNum ? desc->multisample.sampleNum : 1;

                NSError* err = nil;
                id<MTLRenderPipelineState> rps = nil;
                if (hasMesh)
                {
                    // Object(task)/mesh/fragment pipeline. Mesh shaders ignore vertex input.
                    MTLMeshRenderPipelineDescriptor* pd = [[MTLMeshRenderPipelineDescriptor alloc] init];
                    pd.objectFunction = objFn; // nil for a mesh-only pipeline
                    pd.meshFunction = meshFn;
                    pd.fragmentFunction = fsFn;
                    pd.rasterSampleCount = samples;
                    setupColor(pd.colorAttachments);
                    if (hasD) pd.depthAttachmentPixelFormat = depthFmt;
                    if (hasS) pd.stencilAttachmentPixelFormat = depthFmt;
                    rps = [d->Device() newRenderPipelineStateWithMeshDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
                    [pd release];
                }
                else
                {
                    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
                    pd.vertexFunction = vsFn;
                    pd.fragmentFunction = fsFn;
                    pd.rasterSampleCount = samples;
                    pd.inputPrimitiveTopology = ToMtlTopologyClass(desc->inputAssembly.topology);
                    // Vertex input: one MTLVertexBufferLayout per stream at its reserved (high) buffer
                    // index; attribute index == its array index (== SPIR-V location, as the GL/WGPU
                    // backends assume).
                    if (desc->vertexInput.streamNum > 0)
                    {
                        MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
                        for (uint32_t s = 0; s < desc->vertexInput.streamNum; ++s)
                        {
                            const VriVertexStreamDesc& stream = desc->vertexInput.streams[s];
                            const uint32_t bufIdx = VertexBufferIndex(stream.bindingSlot);
                            vd.layouts[bufIdx].stride = stream.stride;
                            vd.layouts[bufIdx].stepFunction = stream.stepRate == VriVertexStepRate_PerInstance
                                                            ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
                            vd.layouts[bufIdx].stepRate = 1;
                        }
                        for (uint32_t a = 0; a < desc->vertexInput.attributeNum; ++a)
                        {
                            const VriVertexAttributeDesc& attr = desc->vertexInput.attributes[a];
                            const VriVertexStreamDesc& stream = desc->vertexInput.streams[attr.streamIndex];
                            vd.attributes[a].format = ToMtlVertexFormat(attr.format);
                            vd.attributes[a].offset = attr.offset;
                            vd.attributes[a].bufferIndex = VertexBufferIndex(stream.bindingSlot);
                        }
                        pd.vertexDescriptor = vd;
                    }
                    setupColor(pd.colorAttachments);
                    if (hasD) pd.depthAttachmentPixelFormat = depthFmt;
                    if (hasS) pd.stencilAttachmentPixelFormat = depthFmt;
                    // Pipeline cache (ext/vri_ext_pipeline_cache.h): add this pipeline's functions to the
                    // MTLBinaryArchive (populate, best-effort) and bind the archive so creation reuses any
                    // cached binary - the basis of fast warm startup across runs.
                    if (desc->pipelineCache)
                    {
                        PipelineCacheMTL* cache = PCache(desc->pipelineCache);
                        NSError* ae = nil;
                        [cache->archive addRenderPipelineFunctionsWithDescriptor:pd error:&ae];
                        cache->dirty      = true;
                        pd.binaryArchives = @[ cache->archive ];
                    }
                    rps = [d->Device() newRenderPipelineStateWithDescriptor:pd error:&err];
                    [pd release];
                }
                if (vsFn) [vsFn release];
                if (fsFn) [fsFn release];
                if (objFn) [objFn release];
                if (meshFn) [meshFn release];
                if (!rps)
                {
                    std::string m = "newRenderPipelineState failed: ";
                    m += err ? [[err localizedDescription] UTF8String] : "unknown";
                    d->ReportError(m.c_str());
                    return VriResult_Failure;
                }

                // Depth/stencil state object (separate from the pipeline in Metal). Always built and
                // always bound (see CmdSetPipeline): a Metal render encoder keeps the last-set
                // depth-stencil state across draws, so a depth-test-off pipeline (e.g. ImGui drawn
                // after a 3D pass) must explicitly install a compare=Always / no-write state or it
                // would inherit the previous pipeline's test and get depth-culled.
                id<MTLDepthStencilState> dss = nil;
                const VriDepthStencilDesc& ds = desc->depthStencil;
                {
                    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
                    dsd.depthCompareFunction = ds.depthTest ? ToMtlCompare(ds.depthCompareOp) : MTLCompareFunctionAlways;
                    dsd.depthWriteEnabled = ds.depthWrite ? YES : NO;
                    if (ds.stencilTest)
                    {
                        auto face = [](const VriStencilOpDesc& s) {
                            MTLStencilDescriptor* f = [[MTLStencilDescriptor alloc] init];
                            f.stencilCompareFunction = ToMtlCompare(s.compareOp);
                            f.stencilFailureOperation = ToMtlStencilOp(s.failOp);
                            f.depthFailureOperation = ToMtlStencilOp(s.depthFailOp);
                            f.depthStencilPassOperation = ToMtlStencilOp(s.passOp);
                            f.readMask = s.compareMask;
                            f.writeMask = s.writeMask;
                            return f;
                        };
                        MTLStencilDescriptor* frontF = face(ds.front);
                        MTLStencilDescriptor* backF = face(ds.back);
                        dsd.frontFaceStencil = frontF;
                        dsd.backFaceStencil = backF;
                        [frontF release];
                        [backF release];
                    }
                    dss = [d->Device() newDepthStencilStateWithDescriptor:dsd];
                    [dsd release];
                }

                PipelineMTL* p = new PipelineMTL{};
                p->device = d;
                p->isCompute = false;
                p->bufferSizeStages = bufferSizeStages;
                p->render = rps;
                p->depthStencil = dss;
                p->primType = ToMtlPrimitive(desc->inputAssembly.topology);
                p->cull = ToMtlCull(desc->rasterization.cullMode);
                p->winding = ToMtlWinding(desc->rasterization.frontFace);
                p->fill = desc->rasterization.polygonMode == VriPolygonMode_Line ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
                p->depthClampEnable = desc->rasterization.depthClamp != VRI_FALSE;
                p->stencilTest = ds.stencilTest != VRI_FALSE;
                p->stencilReference = ds.front.reference;
                p->isMesh = hasMesh;
                p->objectTG = objTG;
                p->meshTG = meshTG;
                for (uint32_t i = 0; i < desc->shaderNum; ++i)
                    p->stageMask |= desc->shaders[i].stage;
                p->viewCount = viewCount;
                p->viewBase = viewMask ? static_cast<uint32_t>(__builtin_ctz(viewMask)) : 0;
                *out = ToHandle(p);
                return VriResult_Success;
            }
        }

        VriResult VRI_CALL CreateComputePipeline(VriDevice* device, const VriComputePipelineDesc* desc, VriPipeline** out)
        {
            @autoreleasepool
            {
                DeviceMTL* d = Dev(device);
                const PipelineLayoutMTL* pl = desc->pipelineLayout ? PLc(desc->pipelineLayout) : nullptr;
                MslResult msl = SpirvToMsl(d, pl, desc->shader, spv::ExecutionModelGLCompute);
                id<MTLFunction> fn = MakeFunction(d, msl);
                if (!fn) return VriResult_Failure;

                NSError* err = nil;
                id<MTLComputePipelineState> cps = nil;
                if (desc->pipelineCache)
                {
                    // Populate + reuse the MTLBinaryArchive (see CreateGraphicsPipeline).
                    MTLComputePipelineDescriptor* cd = [[MTLComputePipelineDescriptor alloc] init];
                    cd.computeFunction      = fn;
                    PipelineCacheMTL* cache = PCache(desc->pipelineCache);
                    NSError* ae = nil;
                    [cache->archive addComputePipelineFunctionsWithDescriptor:cd error:&ae];
                    cache->dirty      = true;
                    cd.binaryArchives = @[ cache->archive ];
                    cps = [d->Device() newComputePipelineStateWithDescriptor:cd
                                                                     options:MTLPipelineOptionNone
                                                                  reflection:nil
                                                                       error:&err];
                    [cd release];
                }
                else
                    cps = [d->Device() newComputePipelineStateWithFunction:fn error:&err];
                [fn release];
                if (!cps)
                {
                    std::string m = "newComputePipelineState failed: ";
                    m += err ? [[err localizedDescription] UTF8String] : "unknown";
                    d->ReportError(m.c_str());
                    return VriResult_Failure;
                }
                PipelineMTL* p = new PipelineMTL{};
                p->device = d;
                p->isCompute = true;
                p->compute = cps;
                p->threadsPerThreadgroup = msl.localSize;
                p->stageMask = VriShaderStage_Compute;
                p->bufferSizeStages = msl.needsBufferSizes ? VriShaderStage_Compute : 0;
                *out = ToHandle(p);
                return VriResult_Success;
            }
        }

        void VRI_CALL DestroyPipeline(VriPipeline* pipeline)
        {
            if (!pipeline) return;
            PipelineMTL* p = Pipe(pipeline);
            if (p->render) [p->render release];
            if (p->depthStencil) [p->depthStencil release];
            if (p->compute) [p->compute release];
            delete p;
        }

        // ---- descriptor pools / sets ---------------------------------------
        VriResult VRI_CALL CreateDescriptorPool(VriDevice* device, const VriDescriptorPoolDesc*, VriDescriptorPool** out)
        {
            *out = ToHandle(new DescriptorPoolMTL{Dev(device), {}});
            return VriResult_Success;
        }
        void DestroyDescriptorSet(DescriptorSetMTL* s)
        {
            if (s->argBuffer) [s->argBuffer release];
            delete s;
        }
        void VRI_CALL ResetDescriptorPool(VriDescriptorPool* pool)
        {
            DescriptorPoolMTL* p = DPool(pool);
            for (DescriptorSetMTL* s : p->sets) DestroyDescriptorSet(s);
            p->sets.clear();
        }
        void VRI_CALL DestroyDescriptorPool(VriDescriptorPool* pool)
        {
            if (!pool) return;
            ResetDescriptorPool(pool);
            delete DPool(pool);
        }
        VriResult VRI_CALL AllocateDescriptorSets(VriDescriptorPool* pool, const VriPipelineLayout* layout, uint32_t setIndex, VriDescriptorSet** outSets, uint32_t setNum)
        {
            DescriptorPoolMTL* p = DPool(pool);
            const PipelineLayoutMTL* l = PLc(layout);
            if (setIndex >= l->setBindings.size())
                return VriResult_InvalidArgument;
            const SetLayoutMTL& sl = l->setLayouts[setIndex];
            for (uint32_t i = 0; i < setNum; ++i)
            {
                DescriptorSetMTL* s = new DescriptorSetMTL{p->device, l, setIndex, {}};
                if (sl.model == SetBindingModel::ArgumentBuffer)
                {
                    // One 8-byte entry per [[id(n)]]. Shared storage: Apple GPUs read argument
                    // buffers from unified memory, so the entries are written in place with no
                    // staging copy. Zeroed, so a partially-bound set reads null descriptors
                    // rather than stale handles.
                    const NSUInteger tableOffset = sl.argEntryNum * kMtlArgBufferEntrySize;
                    const NSUInteger length = tableOffset + sl.argEntryNum * sizeof(uint32_t);
                    s->argBuffer = [p->device->Device() newBufferWithLength:length
                                                                   options:MTLResourceStorageModeShared];
                    if (!s->argBuffer)
                    {
                        p->device->ReportError("failed to allocate a descriptor set's argument buffer");
                        delete s;
                        return VriResult_Failure;
                    }
                    std::memset([s->argBuffer contents], 0, length);
                    s->entries.resize(sl.argEntryNum - 1);
                    auto* words = static_cast<uint64_t*>([s->argBuffer contents]);
                    words[sl.argEntryNum - 1] = [s->argBuffer gpuAddress] + tableOffset;
                }
                p->sets.push_back(s);
                outSets[i] = ToHandle(s);
            }
            return VriResult_Success;
        }

        // Write one descriptor into an argument buffer entry. Metal 3 / Tier 2 argument buffers
        // are plain 8-byte-per-entry buffers: an MTLResourceID for a texture/sampler/acceleration
        // structure, a 64-bit GPU address for a `constant T*`.
        void EncodeArgument(DescriptorSetMTL* s, uint32_t entry, VriDescriptorType type, const DescriptorMTL* dsc)
        {
            if (entry >= s->entries.size())
                return; // out of the set's declared range; nothing sane to write
            uint64_t* slot = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>([s->argBuffer contents]) +
                                                         entry * kMtlArgBufferEntrySize);
            DescriptorSetMTL::Entry e{};
            *slot = 0; // null descriptor unless something is written below
            if (dsc)
            {
                // MTLResourceID is the 8-byte handle an argument-buffer entry holds; it is
                // returned by value, so it is copied through a named local.
                if (type == VriDescriptorType_AccelerationStructure && dsc->accel)
                {
                    const MTLResourceID rid = dsc->accel.gpuResourceID;
                    std::memcpy(slot, &rid, sizeof(uint64_t));
                    e.resource = dsc->accel;
                    e.tlas = dsc->accelObj; // a TLAS's referenced BLASes need residency too
                }
                else if (type == VriDescriptorType_Sampler && dsc->sampler)
                {
                    const MTLResourceID rid = dsc->sampler.gpuResourceID;
                    std::memcpy(slot, &rid, sizeof(uint64_t));
                    // Sampler states are not MTLResources and need no residency call.
                }
                else if (IsTextureType(type) && dsc->texture)
                {
                    const MTLResourceID rid = dsc->texture.gpuResourceID;
                    std::memcpy(slot, &rid, sizeof(uint64_t));
                    e.resource = dsc->texture;
                    e.writable = type == VriDescriptorType_StorageTexture;
                }
                else if (IsBufferType(type) && dsc->buffer)
                {
                    const uint64_t address = [dsc->buffer gpuAddress] + dsc->bufferOffset;
                    std::memcpy(slot, &address, sizeof(uint64_t));
                    e.resource = dsc->buffer;
                    e.writable = type == VriDescriptorType_StorageBuffer;
                }
            }
            const auto& sl = s->layout->setLayouts[s->setIndex];
            auto* sizes = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([s->argBuffer contents]) +
                                                       sl.argEntryNum * kMtlArgBufferEntrySize);
            sizes[entry] = dsc && dsc->buffer && IsBufferType(type) ? static_cast<uint32_t>(dsc->bufferRange) : 0;
            s->entries[entry] = e;
            s->residencyDirty = true;
        }

        // Flatten the per-entry residency into the two arrays useResources: wants. Duplicates are
        // harmless (the same texture bound twice is one residency fact), so this keeps insertion
        // order rather than paying for a set.
        void RebuildResidency(DescriptorSetMTL* s)
        {
            s->residentRead.clear();
            s->residentReadWrite.clear();
            s->residentTlas.clear();
            for (const DescriptorSetMTL::Entry& e : s->entries)
            {
                if (e.tlas) s->residentTlas.push_back(e.tlas);
                if (!e.resource) continue;
                (e.writable ? s->residentReadWrite : s->residentRead).push_back(e.resource);
            }
            s->residencyDirty = false;
        }

        void VRI_CALL UpdateDescriptorRanges(VriDescriptorSet* set, uint32_t baseRange, uint32_t rangeNum, const VriDescriptorRangeUpdateDesc* updates)
        {
            DescriptorSetMTL* s = DSet(set);
            const std::vector<BindingMTL>& ranges = s->layout->setBindings[s->setIndex];
            const bool argBuffer = s->argBuffer != nil;
            for (uint32_t r = 0; r < rangeNum; ++r)
            {
                const VriDescriptorRangeUpdateDesc& u = updates[r];
                const BindingMTL& info = ranges[baseRange + r];
                for (uint32_t k = 0; k < u.descriptorNum; ++k)
                {
                    const uint32_t index = info.mslIndex + u.baseDescriptor + k;
                    if (argBuffer)
                    {
                        EncodeArgument(s, index, info.type, Desc(u.descriptors[k]));
                        continue;
                    }
                    DescriptorSetMTL::Bound b{};
                    b.mslIndex = index;
                    b.type = info.type;
                    b.stages = info.stages;
                    b.desc = Desc(u.descriptors[k]);
                    // Replace an existing binding at this slot, else append.
                    bool replaced = false;
                    for (DescriptorSetMTL::Bound& e : s->bound)
                        if (e.mslIndex == b.mslIndex && e.type == b.type) { e = b; replaced = true; break; }
                    if (!replaced) s->bound.push_back(b);
                }
            }
        }

        // ---- synchronization (MTLSharedEvent timeline) ---------------------
        VriResult VRI_CALL CreateFence(VriDevice* device, uint64_t initialValue, VriFence** out)
        {
            id<MTLSharedEvent> ev = [Dev(device)->Device() newSharedEvent];
            if (!ev) return VriResult_Failure;
            ev.signaledValue = initialValue;
            *out = ToHandle(new FenceMTL{Dev(device), ev});
            return VriResult_Success;
        }
        void VRI_CALL DestroyFence(VriFence* fence)
        {
            if (!fence) return;
            FenceMTL* f = Fen(fence);
            if (f->event) [f->event release];
            delete f;
        }
        uint64_t VRI_CALL GetFenceValue(VriFence* fence) { return [Fen(fence)->event signaledValue]; }
        void VRI_CALL Wait(VriFence* fence, uint64_t value)
        {
            FenceMTL* f = Fen(fence);
            if ([f->event signaledValue] >= value)
                return;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [f->event notifyListener:f->device->EventListener()
                             atValue:value
                               block:^(id<MTLSharedEvent>, uint64_t) {
                                 dispatch_semaphore_signal(sem);
                               }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            dispatch_release(sem);
        }

        VriResult VRI_CALL WaitForFence(VriFence* fence, uint64_t value, uint64_t timeoutNs)
        {
            if (!fence)
                return VriResult_InvalidArgument;
            if (timeoutNs == UINT64_MAX)
            {
                Wait(fence, value);
                return VriResult_Success;
            }
            core::WaitDeadline deadline(timeoutNs);
            while (GetFenceValue(fence) < value)
            {
                if (!deadline.Remaining())
                    return VriResult_Timeout;
                deadline.Pause();
            }
            return VriResult_Success;
        }

        // ---- render pass / draw --------------------------------------------
        void VRI_CALL CmdBeginRendering(VriCommandBuffer* cmd, const VriAttachmentsDesc* a)
        {
            @autoreleasepool
            {
                CommandBufferMTL* c = CB(cmd);
                EndAux(c);
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor]; // autoreleased
                for (uint32_t i = 0; i < a->colorNum; ++i)
                {
                    const VriAttachmentDesc& src = a->colors[i];
                    MTLRenderPassColorAttachmentDescriptor* ca = rp.colorAttachments[i];
                    ca.texture = Desc(src.view)->texture;
                    ca.loadAction = ToMtlLoadAction(src.loadOp);
                    ca.clearColor = MTLClearColorMake(src.clearValue.color.f32[0], src.clearValue.color.f32[1],
                                                      src.clearValue.color.f32[2], src.clearValue.color.f32[3]);
                    if (src.resolveView)
                    {
                        ca.resolveTexture = Desc(src.resolveView)->texture;
                        ca.storeAction = src.storeOp == VriAttachmentStoreOp_DontCare
                                       ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
                    }
                    else
                        ca.storeAction = ToMtlStoreAction(src.storeOp);
                }
                if (a->depth)
                {
                    MTLRenderPassDepthAttachmentDescriptor* da = rp.depthAttachment;
                    da.texture = Desc(a->depth->view)->texture;
                    da.loadAction = ToMtlLoadAction(a->depth->loadOp);
                    da.storeAction = ToMtlStoreAction(a->depth->storeOp);
                    da.clearDepth = a->depth->clearValue.depthStencil.depth;
                }
                auto mtlHasStencil = [](MTLPixelFormat f) {
                    return f == MTLPixelFormatStencil8 || f == MTLPixelFormatDepth32Float_Stencil8 ||
                           f == MTLPixelFormatDepth24Unorm_Stencil8 || f == MTLPixelFormatX32_Stencil8 ||
                           f == MTLPixelFormatX24_Stencil8;
                };
                if (a->stencil)
                {
                    MTLRenderPassStencilAttachmentDescriptor* sa = rp.stencilAttachment;
                    sa.texture = Desc(a->stencil->view)->texture;
                    sa.loadAction = ToMtlLoadAction(a->stencil->loadOp);
                    sa.storeAction = ToMtlStoreAction(a->stencil->storeOp);
                    sa.clearStencil = a->stencil->clearValue.depthStencil.stencil;
                }
                else if (a->depth)
                {
                    // Combined depth-stencil view: mirror the depth attachment onto the stencil slot.
                    id<MTLTexture> dt = Desc(a->depth->view)->texture;
                    if (dt && mtlHasStencil([dt pixelFormat]))
                    {
                        MTLRenderPassStencilAttachmentDescriptor* sa = rp.stencilAttachment;
                        sa.texture = dt;
                        sa.loadAction = ToMtlLoadAction(a->depth->loadOp);
                        sa.storeAction = ToMtlStoreAction(a->depth->storeOp);
                        sa.clearStencil = a->depth->clearValue.depthStencil.stencil;
                    }
                }

                // Multiview (single-pass stereo): a non-zero viewMask renders to that many array slices
                // in one pass; the shader writes [[render_target_array_index]] per view (see CmdDraw).
                if (a->viewMask)
                    rp.renderTargetArrayLength = static_cast<NSUInteger>(__builtin_popcount(a->viewMask));

                // Bind the per-command-buffer visibility-result buffer so occlusion queries
                // (CmdBeginQuery/CmdEndQuery) can write sample counts into a fresh slot. Lazily created,
                // reused across BeginCommandBuffer resets; capacity caps occlusion queries per buffer.
                if (!c->visBuffer)
                    c->visBuffer = [c->device->Device() newBufferWithLength:kMtlMaxOcclusionSlots * sizeof(uint64_t)
                                                                   options:MTLResourceStorageModeShared];
                rp.visibilityResultBuffer = c->visBuffer;

                AttachTimestampSamples(c, rp);
                c->renderEnc = [[c->cmd renderCommandEncoderWithDescriptor:rp] retain];
                c->residentTlas.clear();
                // Apply a graphics pipeline that was bound before this encoder existed (CmdSetPipeline can
                // legally run before CmdBeginRendering; on Metal the pipeline must land on a live encoder).
                // Only a genuinely-deferred pipeline is re-applied - not a stale one left bound by a prior
                // pass (whose attachment formats would mismatch this render pass).
                if (c->renderPipelineDeferred && c->boundPipeline && !c->boundPipeline->isCompute)
                {
                    c->renderPipelineDeferred = false;
                    ApplyRenderPipeline(c);
                    ApplyBindings(c);
                }
            }
        }

        void VRI_CALL CmdEndRendering(VriCommandBuffer* cmd)
        {
            CommandBufferMTL* c = CB(cmd);
            if (c->renderEnc) { [c->renderEnc endEncoding]; [c->renderEnc release]; c->renderEnc = nil; }
        }

        void VRI_CALL CmdSetViewports(VriCommandBuffer* cmd, const VriViewport* vps, uint32_t num)
        {
            if (num == 0 || !CB(cmd)->renderEnc) return;
            std::vector<MTLViewport>& v = CB(cmd)->viewports;
            v.resize(num);
            for (uint32_t i = 0; i < num; ++i)
                v[i] = (MTLViewport){vps[i].x, vps[i].y, vps[i].width, vps[i].height, vps[i].minDepth, vps[i].maxDepth};
            [CB(cmd)->renderEnc setViewports:v.data() count:num];
        }

        void VRI_CALL CmdSetScissors(VriCommandBuffer* cmd, const VriRect* rects, uint32_t num)
        {
            if (num == 0 || !CB(cmd)->renderEnc) return;
            std::vector<MTLScissorRect>& r = CB(cmd)->scissors;
            r.resize(num);
            for (uint32_t i = 0; i < num; ++i)
                r[i] = (MTLScissorRect){(NSUInteger)(rects[i].x < 0 ? 0 : rects[i].x),
                                        (NSUInteger)(rects[i].y < 0 ? 0 : rects[i].y),
                                        rects[i].width, rects[i].height};
            [CB(cmd)->renderEnc setScissorRects:r.data() count:num];
        }

        void VRI_CALL CmdSetPipelineLayout(VriCommandBuffer* cmd, VriPipelineLayout* layout)
        {
            CommandBufferMTL* c = CB(cmd);
            if (c->boundLayout != PLc(layout))
            {
                c->boundSets.clear(); c->constants.clear();
            }
            c->boundLayout = PLc(layout);
        }

        // Apply the bound graphics pipeline's state to the active render encoder. A Metal render
        // pipeline can only be set on a live encoder, but VRI's contract (like Vulkan/D3D12) lets
        // CmdSetPipeline run before CmdBeginRendering - so this is called from BOTH: from
        // CmdSetPipeline when an encoder is already open, and from CmdBeginRendering to (re)apply
        // the pipeline that was bound before the encoder existed.
        void ApplyRenderPipeline(CommandBufferMTL* c)
        {
            const PipelineMTL* p = c->boundPipeline;
            [c->renderEnc setRenderPipelineState:p->render];
            [c->renderEnc setCullMode:p->cull];
            [c->renderEnc setFrontFacingWinding:p->winding];
            [c->renderEnc setTriangleFillMode:p->fill];
            [c->renderEnc setDepthClipMode:p->depthClampEnable ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            if (p->depthStencil) [c->renderEnc setDepthStencilState:p->depthStencil];
            if (p->stencilTest)  [c->renderEnc setStencilReferenceValue:p->stencilReference];
            // Multiview: SPIRV-Cross reads spvViewMask[{base,count}] at a fixed buffer slot to derive
            // gl_ViewIndex from the (amplified-by-instancing) instance id; bind it to both stages.
            if (p->viewCount)
            {
                const uint32_t vm[2] = {p->viewBase, p->viewCount};
                [c->renderEnc setVertexBytes:vm length:sizeof(vm) atIndex:kMtlViewMaskBufferIndex];
                [c->renderEnc setFragmentBytes:vm length:sizeof(vm) atIndex:kMtlViewMaskBufferIndex];
            }
        }

        void VRI_CALL CmdSetPipeline(VriCommandBuffer* cmd, VriPipeline* pipeline)
        {
            CommandBufferMTL* c = CB(cmd);
            PipelineMTL* p = Pipe(pipeline);
            c->boundPipeline = p;
            if (p->isCompute)
            {
                EnsureCompute(c);
                [c->computeEnc setComputePipelineState:p->compute];
                ApplyBindings(c);
                return;
            }
            EndAux(c);
            // Defer to CmdBeginRendering when set before the render pass opens (valid per the VRI
            // contract; a Metal render pipeline can only be applied to a live encoder).
            if (!c->renderEnc) { c->renderPipelineDeferred = true; return; }
            c->renderPipelineDeferred = false;
            ApplyRenderPipeline(c);
            ApplyBindings(c);
        }

        // Residency declarations survive pipeline/set switches within one native encoder.
        // A TLAS rebuild uses a separate acceleration-structure encoder; the next render/compute
        // encoder clears this list before any binding, so rebuilt BLAS membership is declared again.
        void MakeBlasResident(CommandBufferMTL* c, AccelerationStructureMTL* tlas, MTLRenderStages stages = 0)
        {
            if (!tlas || tlas->residentBlas.empty()) return;
            for (const auto& declared : c->residentTlas)
                if (declared.first == tlas && declared.second == stages) return;
            if (c->computeEnc)
                [c->computeEnc useResources:tlas->residentBlas.data() count:tlas->residentBlas.size()
                                     usage:MTLResourceUsageRead];
            else if (c->renderEnc)
                [c->renderEnc useResources:tlas->residentBlas.data() count:tlas->residentBlas.size()
                                    usage:MTLResourceUsageRead stages:stages];
            else return;
            c->residentTlas.emplace_back(tlas, stages);
        }

        void BindOne(CommandBufferMTL* c, const DescriptorSetMTL::Bound& b)
        {
            const DescriptorMTL* dsc = b.desc;
            if (!dsc) return;
            if (c->computeEnc)
            {
                if (b.type == VriDescriptorType_AccelerationStructure && dsc->accel)
                {
                    [c->computeEnc setAccelerationStructure:dsc->accel atBufferIndex:b.mslIndex];
                    // A TLAS instances BLASes that the GPU traverses into; Metal keeps the bound TLAS
                    // resident but NOT those BLASes, so they get evicted after a while and traversal
                    // silently returns no hits. Mark each referenced BLAS resident for this dispatch.
                    if (dsc->accelObj)
                        MakeBlasResident(c, dsc->accelObj);
                }
                else if (b.type == VriDescriptorType_Sampler && dsc->sampler)
                    [c->computeEnc setSamplerState:dsc->sampler atIndex:b.mslIndex];
                else if (IsTextureType(b.type) && dsc->texture)
                    [c->computeEnc setTexture:dsc->texture atIndex:b.mslIndex];
                else if (IsBufferType(b.type) && dsc->buffer)
                    [c->computeEnc setBuffer:dsc->buffer offset:dsc->bufferOffset atIndex:b.mslIndex];
                return;
            }
            if (!c->renderEnc) return;
            if (b.type == VriDescriptorType_AccelerationStructure && dsc->accel)
            {
                // NOTE: MTLRenderCommandEncoder has no mesh/object acceleration-structure
                // binding (ray queries from the mesh/object stage aren't exposed), so AS
                // bindings stay vertex/fragment only.
                if (b.stages & VriShaderStage_Vertex)   [c->renderEnc setVertexAccelerationStructure:dsc->accel atBufferIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Fragment) [c->renderEnc setFragmentAccelerationStructure:dsc->accel atBufferIndex:b.mslIndex];
                if (dsc->accelObj) // keep the TLAS's referenced BLASes resident (see the compute path above)
                {
                    MTLRenderStages st = (MTLRenderStages)(((b.stages & VriShaderStage_Vertex)   ? MTLRenderStageVertex : 0) |
                                                           ((b.stages & VriShaderStage_Fragment) ? MTLRenderStageFragment : 0) |
                                                           ((b.stages & VriShaderStage_Mesh)     ? MTLRenderStageMesh : 0) |
                                                           ((b.stages & VriShaderStage_Task)     ? MTLRenderStageObject : 0));
                    MakeBlasResident(c, dsc->accelObj, st);
                }
            }
            else if (b.type == VriDescriptorType_Sampler && dsc->sampler)
            {
                if (b.stages & VriShaderStage_Vertex)   [c->renderEnc setVertexSamplerState:dsc->sampler atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Fragment) [c->renderEnc setFragmentSamplerState:dsc->sampler atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Mesh)     [c->renderEnc setMeshSamplerState:dsc->sampler atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Task)     [c->renderEnc setObjectSamplerState:dsc->sampler atIndex:b.mslIndex];
            }
            else if (IsTextureType(b.type) && dsc->texture)
            {
                if (b.stages & VriShaderStage_Vertex)   [c->renderEnc setVertexTexture:dsc->texture atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Fragment) [c->renderEnc setFragmentTexture:dsc->texture atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Mesh)     [c->renderEnc setMeshTexture:dsc->texture atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Task)     [c->renderEnc setObjectTexture:dsc->texture atIndex:b.mslIndex];
            }
            else if (IsBufferType(b.type) && dsc->buffer)
            {
                if (b.stages & VriShaderStage_Vertex)   [c->renderEnc setVertexBuffer:dsc->buffer offset:dsc->bufferOffset atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Fragment) [c->renderEnc setFragmentBuffer:dsc->buffer offset:dsc->bufferOffset atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Mesh)     [c->renderEnc setMeshBuffer:dsc->buffer offset:dsc->bufferOffset atIndex:b.mslIndex];
                if (b.stages & VriShaderStage_Task)     [c->renderEnc setObjectBuffer:dsc->buffer offset:dsc->bufferOffset atIndex:b.mslIndex];
            }
        }

        // Bind an argument-buffer set: the argument buffer itself goes to its reserved MTLBuffer
        // slot, then everything it points at is made resident for this encoder. Metal tracks
        // residency for directly-bound resources only; a resource reachable solely through an
        // argument buffer is otherwise free to be evicted, and reads from it return undefined
        // data (the same failure mode as the TLAS/BLAS case in BindOne).
        void BindArgumentBufferSet(CommandBufferMTL* c, DescriptorSetMTL* s)
        {
            const SetLayoutMTL& sl = s->layout->setLayouts[s->setIndex];
            if (s->residencyDirty)
                RebuildResidency(s);
            const NSUInteger readNum = s->residentRead.size();
            const NSUInteger writeNum = s->residentReadWrite.size();
            if (c->computeEnc)
            {
                [c->computeEnc setBuffer:s->argBuffer offset:0 atIndex:sl.argBufferSlot];
                if (readNum)  [c->computeEnc useResources:s->residentRead.data() count:readNum usage:MTLResourceUsageRead];
                if (writeNum) [c->computeEnc useResources:s->residentReadWrite.data() count:writeNum
                                                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                for (AccelerationStructureMTL* tlas : s->residentTlas)
                    MakeBlasResident(c, tlas);
                return;
            }
            if (!c->renderEnc) return;
            // Every compiled stage declares the argument buffer, so bind it to all of the bound
            // pipeline's stages - not just the stages the set's ranges name. Falling back to the
            // set's own stages covers CmdSetDescriptorSet arriving before a pipeline is bound.
            const VriShaderStageFlags st = c->boundPipeline ? c->boundPipeline->stageMask : sl.argStages;
            if (st & VriShaderStage_Vertex)   [c->renderEnc setVertexBuffer:s->argBuffer offset:0 atIndex:sl.argBufferSlot];
            if (st & VriShaderStage_Fragment) [c->renderEnc setFragmentBuffer:s->argBuffer offset:0 atIndex:sl.argBufferSlot];
            if (st & VriShaderStage_Mesh)     [c->renderEnc setMeshBuffer:s->argBuffer offset:0 atIndex:sl.argBufferSlot];
            if (st & VriShaderStage_Task)     [c->renderEnc setObjectBuffer:s->argBuffer offset:0 atIndex:sl.argBufferSlot];
            const MTLRenderStages stages = (MTLRenderStages)(((st & VriShaderStage_Vertex)   ? MTLRenderStageVertex : 0) |
                                                             ((st & VriShaderStage_Fragment) ? MTLRenderStageFragment : 0) |
                                                             ((st & VriShaderStage_Mesh)     ? MTLRenderStageMesh : 0) |
                                                             ((st & VriShaderStage_Task)     ? MTLRenderStageObject : 0));
            if (readNum)  [c->renderEnc useResources:s->residentRead.data() count:readNum
                                               usage:MTLResourceUsageRead stages:stages];
            if (writeNum) [c->renderEnc useResources:s->residentReadWrite.data() count:writeNum
                                               usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:stages];
            for (AccelerationStructureMTL* tlas : s->residentTlas)
                MakeBlasResident(c, tlas, stages);
        }

        void BindDescriptorSet(CommandBufferMTL* c, const VriDescriptorSet* set)
        {
            if (!set) return;
            DescriptorSetMTL* s = const_cast<DescriptorSetMTL*>(reinterpret_cast<const DescriptorSetMTL*>(set));
            if (s->argBuffer)
            {
                BindArgumentBufferSet(c, s);
                return;
            }
            for (const DescriptorSetMTL::Bound& b : s->bound)
                BindOne(c, b);
        }

        // OpArrayLength is lowered to a uint byte-size table indexed by the mapped
        // Metal buffer slot. Snapshot it into the encoder so later descriptor updates
        // cannot mutate a previously recorded dispatch's lengths.
        void ApplyBufferSizes(CommandBufferMTL* c)
        {
            if (!c->boundLayout || !c->boundPipeline || !c->boundPipeline->bufferSizeStages) return;
            uint32_t sizes[kMaxMtlBuffers] = {};
            for (const auto* handle : c->boundSets)
            {
                if (!handle) continue;
                const auto* set = reinterpret_cast<const DescriptorSetMTL*>(handle);
                if (set->argBuffer) continue;
                for (const auto& b : set->bound)
                    if (IsBufferType(b.type) && b.desc && b.mslIndex < kMaxMtlBuffers)
                        sizes[b.mslIndex] = static_cast<uint32_t>(b.desc->bufferRange);
            }
            const uint32_t index = c->boundLayout->bufferSizeBufferIndex;
            const auto stages = c->boundPipeline->bufferSizeStages;
            if (c->computeEnc) [c->computeEnc setBytes:sizes length:sizeof(sizes) atIndex:index];
            else if (c->renderEnc)
            {
                if (stages & VriShaderStage_Vertex) [c->renderEnc setVertexBytes:sizes length:sizeof(sizes) atIndex:index];
                if (stages & VriShaderStage_Fragment) [c->renderEnc setFragmentBytes:sizes length:sizeof(sizes) atIndex:index];
                if (stages & VriShaderStage_Mesh) [c->renderEnc setMeshBytes:sizes length:sizeof(sizes) atIndex:index];
                if (stages & VriShaderStage_Task) [c->renderEnc setObjectBytes:sizes length:sizeof(sizes) atIndex:index];
            }
        }

        void VRI_CALL CmdSetDescriptorSet(VriCommandBuffer* cmd, uint32_t index, const VriDescriptorSet* set)
        {
            CommandBufferMTL* c = CB(cmd);
            if (c->boundSets.size() <= index) c->boundSets.resize(index + 1);
            c->boundSets[index] = set;
            BindDescriptorSet(c, set);
            ApplyBufferSizes(c);
        }

        void ApplyConstants(CommandBufferMTL* c)
        {
            if (!c->boundLayout || !c->boundLayout->hasPush || c->constants.empty()) return;
            const void* data = c->constants.data();
            const uint32_t size = (uint32_t)c->constants.size();
            const uint32_t idx = c->boundLayout->pushBufferIndex;
            const VriShaderStageFlags st = c->boundLayout->pushStages;
            if (c->computeEnc)
                [c->computeEnc setBytes:data length:size atIndex:idx];
            else if (c->renderEnc)
            {
                if (st & VriShaderStage_Vertex)   [c->renderEnc setVertexBytes:data length:size atIndex:idx];
                if (st & VriShaderStage_Fragment) [c->renderEnc setFragmentBytes:data length:size atIndex:idx];
                if (st & VriShaderStage_Mesh)     [c->renderEnc setMeshBytes:data length:size atIndex:idx];
                if (st & VriShaderStage_Task)     [c->renderEnc setObjectBytes:data length:size atIndex:idx];
            }
        }

        void ApplyBindings(CommandBufferMTL* c)
        {
            for (const auto* set : c->boundSets) BindDescriptorSet(c, set);
            ApplyConstants(c);
            ApplyBufferSizes(c);
        }

        void VRI_CALL CmdSetConstants(VriCommandBuffer* cmd, uint32_t, const void* data, uint32_t size)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->boundLayout || !c->boundLayout->hasPush || !data || !size) return;
            if (size > c->boundLayout->pushSize)
            {
                c->device->ReportError("CmdSetConstants: data exceeds the declared push-constant range");
                return;
            }
            // Metal validates the whole constant-buffer argument even when the shader
            // reads only the updated prefix. Preserve the rest across partial updates.
            c->constants.resize(c->boundLayout->pushSize);
            std::memcpy(c->constants.data(), data, size);
            ApplyConstants(c);
        }

        void VRI_CALL CmdSetVertexBuffers(VriCommandBuffer* cmd, uint32_t baseSlot, const VriVertexBufferBinding* bindings, uint32_t num)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->renderEnc) return;
            for (uint32_t i = 0; i < num; ++i)
                [c->renderEnc setVertexBuffer:Buf(bindings[i].buffer)->buffer
                                       offset:bindings[i].offset
                                      atIndex:VertexBufferIndex(baseSlot + i)];
        }

        void VRI_CALL CmdSetIndexBuffer(VriCommandBuffer* cmd, VriBuffer* buffer, uint64_t offset, VriIndexType type)
        {
            CommandBufferMTL* c = CB(cmd);
            c->indexBuffer = Buf(buffer)->buffer;
            c->indexOffset = offset;
            c->indexType = type == VriIndexType_UInt16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
        }

        // Multiview renders N views by amplifying the instance count by N (SPIRV-Cross splits the
        // instance id back into real-instance + view, see CmdSetPipeline); 1x for non-multiview.
        uint32_t MultiviewInstances(const CommandBufferMTL* c, uint32_t instanceNum)
        {
            const uint32_t n = instanceNum ? instanceNum : 1;
            const uint32_t views = c->boundPipeline ? c->boundPipeline->viewCount : 0;
            return views ? n * views : n;
        }

        void VRI_CALL CmdDraw(VriCommandBuffer* cmd, const VriDrawDesc* d)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->renderEnc || !c->boundPipeline) return;
            [c->renderEnc drawPrimitives:c->boundPipeline->primType
                             vertexStart:d->baseVertex
                             vertexCount:d->vertexNum
                           instanceCount:MultiviewInstances(c, d->instanceNum)
                            baseInstance:d->baseInstance];
        }

        void VRI_CALL CmdDrawIndexed(VriCommandBuffer* cmd, const VriDrawIndexedDesc* d)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->renderEnc || !c->boundPipeline || !c->indexBuffer) return;
            const uint32_t idxSize = c->indexType == MTLIndexTypeUInt16 ? 2 : 4;
            [c->renderEnc drawIndexedPrimitives:c->boundPipeline->primType
                                     indexCount:d->indexNum
                                      indexType:c->indexType
                                    indexBuffer:c->indexBuffer
                              indexBufferOffset:c->indexOffset + (uint64_t)d->baseIndex * idxSize
                                  instanceCount:MultiviewInstances(c, d->instanceNum)
                                     baseVertex:d->vertexOffset
                                   baseInstance:d->baseInstance];
        }

        void VRI_CALL CmdDrawIndirect(VriCommandBuffer* cmd, VriBuffer* buffer, uint64_t offset, uint32_t drawNum, uint32_t stride)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->renderEnc || !c->boundPipeline) return;
            for (uint32_t i = 0; i < drawNum; ++i)
                [c->renderEnc drawPrimitives:c->boundPipeline->primType
                              indirectBuffer:Buf(buffer)->buffer
                        indirectBufferOffset:offset + (uint64_t)i * stride];
        }
        // One indexed-indirect draw per record (reads the bound index buffer). The indirect *count*
        // variants stay unsupported - Metal has no count-buffer draw outside indirect command buffers.
        void VRI_CALL CmdDrawIndexedIndirect(
            VriCommandBuffer* cmd, VriBuffer* buffer, uint64_t offset, uint32_t drawNum, uint32_t stride)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->renderEnc || !c->boundPipeline || !c->indexBuffer)
                return;
            for (uint32_t i = 0; i < drawNum; ++i)
                [c->renderEnc drawIndexedPrimitives:c->boundPipeline->primType
                                          indexType:c->indexType
                                        indexBuffer:c->indexBuffer
                                  indexBufferOffset:c->indexOffset
                                     indirectBuffer:Buf(buffer)->buffer
                               indirectBufferOffset:offset + (uint64_t)i * stride];
        }
        void VRI_CALL
        CmdDrawIndirectCount(VriCommandBuffer*, VriBuffer*, uint64_t, VriBuffer*, uint64_t, uint32_t, uint32_t)
        {
        }
        void VRI_CALL
        CmdDrawIndexedIndirectCount(VriCommandBuffer*, VriBuffer*, uint64_t, VriBuffer*, uint64_t, uint32_t, uint32_t)
        {
        }

        void VRI_CALL CmdDispatch(VriCommandBuffer* cmd, const VriDispatchDesc* d)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->boundPipeline) return;
            EnsureCompute(c);
            [c->computeEnc dispatchThreadgroups:MTLSizeMake(d->x, d->y, d->z)
                          threadsPerThreadgroup:c->boundPipeline->threadsPerThreadgroup];
        }

        void VRI_CALL CmdDispatchIndirect(VriCommandBuffer* cmd, VriBuffer* buffer, uint64_t offset)
        {
            CommandBufferMTL* c = CB(cmd);
            if (!c->boundPipeline) return;
            EnsureCompute(c);
            [c->computeEnc dispatchThreadgroupsWithIndirectBuffer:Buf(buffer)->buffer
                                             indirectBufferOffset:offset
                                            threadsPerThreadgroup:c->boundPipeline->threadsPerThreadgroup];
        }

        void VRI_CALL CmdBarrier(VriCommandBuffer*, const VriBarrierGroupDesc*) {} // Metal auto-tracks hazards

        // ---- copies (blit encoder) -----------------------------------------
        // Byte-uniform patterns use blit fill; other uint32 patterns use a cached compute pipeline.
        void VRI_CALL CmdClearStorageBuffer(VriCommandBuffer* cmd, VriBuffer* buffer, uint64_t offset, uint64_t size, uint32_t value)
        {
            CommandBufferMTL* c = CB(cmd);
            id<MTLBuffer> buf = Buf(buffer)->buffer;
            if (offset > buf.length) { c->device->ReportError("Storage-buffer clear offset is out of range"); return; }
            const uint64_t len = size ? size : ((uint64_t)buf.length - offset);
            if ((offset % 4) || (len % 4) || len > buf.length - offset || len / 4 > UINT32_MAX)
            {
                c->device->ReportError("Storage-buffer clear range must fit the buffer and contain whole uint32 words");
                return;
            }
            if (!len) return;
            const uint8_t     b = (uint8_t)(value & 0xFFu);
            if (value != (uint32_t)b * 0x01010101u)
            {
                auto pipeline = c->device->ClearBufferPipeline();
                if (!pipeline) return;
                EnsureCompute(c);
                const uint32_t count = (uint32_t)(len / 4);
                [c->computeEnc setComputePipelineState:pipeline];
                [c->computeEnc setBuffer:buf offset:(NSUInteger)offset atIndex:0];
                [c->computeEnc setBytes:&value length:sizeof(value) atIndex:1];
                [c->computeEnc setBytes:&count length:sizeof(count) atIndex:2];
                [c->computeEnc dispatchThreads:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
                EndAux(c); // The internal pipeline does not replace the caller's bound VRI state.
                return;
            }
            EnsureBlit(c);
            [c->blitEnc fillBuffer:buf range:NSMakeRange((NSUInteger)offset, (NSUInteger)len) value:b];
        }
        void VRI_CALL CmdClearStorageTexture(VriCommandBuffer* cmd, VriTexture* texture, const VriClearColor* value)
        {
            auto* c = CB(cmd);
            auto* t = Tex(texture);
            if (c->renderEnc || t->texture.sampleCount != 1)
            {
                c->device->ReportError("CmdClearStorageTexture requires a single-sampled texture outside a render pass");
                return;
            }
            uint32_t component = 0;
            switch (t->format)
            {
                case VriFormat_R8_UINT: case VriFormat_RG8_UINT: case VriFormat_RGBA8_UINT:
                case VriFormat_R16_UINT: case VriFormat_RG16_UINT: case VriFormat_RGBA16_UINT:
                case VriFormat_R32_UINT: case VriFormat_RG32_UINT: case VriFormat_RGBA32_UINT:
                    component = 1; break;
                case VriFormat_R8_SINT: case VriFormat_RG8_SINT: case VriFormat_RGBA8_SINT:
                case VriFormat_R16_SINT: case VriFormat_RG16_SINT: case VriFormat_RGBA16_SINT:
                case VriFormat_R32_SINT: case VriFormat_RG32_SINT: case VriFormat_RGBA32_SINT:
                    component = 2; break;
                default: break;
            }
            uint32_t dimension = 0;
            id<MTLTexture> target = t->texture;
            id<MTLTexture> view = nil;
            MTLSize grid = MTLSizeMake(target.width, 1, 1);
            switch (target.textureType)
            {
                case MTLTextureType1D: break;
                case MTLTextureType1DArray:
                    dimension = 1; grid.height = target.arrayLength; break;
                case MTLTextureType2D:
                    dimension = 2; grid.height = target.height; break;
                case MTLTextureTypeCube: case MTLTextureTypeCubeArray:
                    // Cube storage is addressed through a writable 2D-array face view.
                    view = [target newTextureViewWithPixelFormat:target.pixelFormat textureType:MTLTextureType2DArray
                        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, target.arrayLength * 6)];
                    if (!view)
                    {
                        c->device->ReportError("Create Metal storage-texture clear cube view failed");
                        return;
                    }
                    target = view;
                    [[fallthrough]];
                case MTLTextureType2DArray:
                    dimension = 3; grid.height = target.height; grid.depth = target.arrayLength; break;
                case MTLTextureType3D:
                    dimension = 4; grid.height = target.height; grid.depth = target.depth; break;
                default:
                    c->device->ReportError("CmdClearStorageTexture: unsupported Metal texture dimension");
                    return;
            }
            auto pipeline = c->device->ClearTexturePipeline(dimension, component);
            if (pipeline)
            {
                EnsureCompute(c);
                [c->computeEnc setComputePipelineState:pipeline];
                [c->computeEnc setTexture:target atIndex:0];
                [c->computeEnc setBytes:value length:sizeof(*value) atIndex:0];
                // Only mip zero is part of the VRI clear contract. Keep the caller's
                // bound VRI pipeline/sets intact when the next encoder is restored.
                [c->computeEnc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
                EndAux(c);
            }
            [view release];
        }
        void VRI_CALL CmdCopyBuffer(VriCommandBuffer* cmd, VriBuffer* dst, VriBuffer* src, const VriBufferCopyDesc* r)
        {
            CommandBufferMTL* c = CB(cmd);
            EnsureBlit(c);
            [c->blitEnc copyFromBuffer:Buf(src)->buffer sourceOffset:r->srcOffset
                              toBuffer:Buf(dst)->buffer destinationOffset:r->dstOffset size:r->size];
        }

        void VRI_CALL CmdCopyTexture(VriCommandBuffer* cmd, VriTexture* dst, VriTexture* src, const VriTextureCopyDesc* region)
        {
            CommandBufferMTL* c = CB(cmd);
            TextureMTL* s = Tex(src);
            TextureMTL* dt = Tex(dst);
            if (core::RejectDesc(*s->device, core::CheckTextureCopy(dst, src, region))) return;
            EnsureBlit(c);
            const uint32_t srcMip = region ? region->src.mip : 0;
            const uint32_t dstMip = region ? region->dst.mip : 0;
            const uint32_t srcSlice = region ? region->src.baseLayer : 0;
            const uint32_t dstSlice = region ? region->dst.baseLayer : 0;
            MTLOrigin so = region ? MTLOriginMake(region->src.x, region->src.y, region->src.z) : MTLOriginMake(0, 0, 0);
            MTLOrigin dorg = region ? MTLOriginMake(region->dst.x, region->dst.y, region->dst.z) : MTLOriginMake(0, 0, 0);
            // A zero size is the source mip's full extent; layerNum slices are copied (0 = one).
            const auto atMip = [&](uint32_t extent) {
                const uint32_t e = extent >> srcMip;
                return e ? e : 1u;
            };
            uint32_t w = (region && region->src.width)  ? region->src.width  : atMip(s->width);
            uint32_t h = (region && region->src.height) ? region->src.height : atMip(s->height);
            uint32_t d = (region && region->src.depth)  ? region->src.depth  : (s->type == VriTextureType_3D ? atMip(s->depth) : 1);
            const uint32_t slices = (region && region->src.layerNum) ? region->src.layerNum : 1;
            for (uint32_t slice = 0; slice < slices; ++slice)
                [c->blitEnc copyFromTexture:s->texture sourceSlice:srcSlice + slice sourceLevel:srcMip sourceOrigin:so sourceSize:MTLSizeMake(w, h, d)
                                  toTexture:dt->texture destinationSlice:dstSlice + slice destinationLevel:dstMip destinationOrigin:dorg];
        }

        void VRI_CALL CmdUploadBufferToTexture(VriCommandBuffer* cmd, VriTexture* dst, VriBuffer* src, const VriBufferTextureCopyDesc* region)
        {
            CommandBufferMTL* c = CB(cmd);
            TextureMTL* t = Tex(dst);
            EnsureBlit(c);
            const uint32_t w = region->texture.width ? region->texture.width : t->width;
            const uint32_t h = region->texture.height ? region->texture.height : t->height;
            const uint32_t d = region->texture.depth ? region->texture.depth : 1;
            const uint32_t block = TextureBlockSize(t->format);
            const uint32_t rowLength = region->bufferRowLength ? region->bufferRowLength : w;
            const uint32_t pitch = ((rowLength + block - 1) / block) * t->texelSize;
            const uint32_t imgHeight = region->bufferImageHeight ? region->bufferImageHeight : h;
            const uint32_t rows = (imgHeight + block - 1) / block;
            MTLOrigin origin = MTLOriginMake(region->texture.x, region->texture.y, region->texture.z);
            [c->blitEnc copyFromBuffer:Buf(src)->buffer
                          sourceOffset:region->bufferOffset
                     sourceBytesPerRow:pitch
                   sourceBytesPerImage:(NSUInteger)pitch * rows
                            sourceSize:MTLSizeMake(w, h, d)
                             toTexture:t->texture
                      destinationSlice:region->texture.baseLayer
                      destinationLevel:region->texture.mip
                     destinationOrigin:origin];
        }

        void VRI_CALL CmdReadbackTextureToBuffer(VriCommandBuffer* cmd, VriBuffer* dst, VriTexture* src, const VriBufferTextureCopyDesc* region)
        {
            CommandBufferMTL* c = CB(cmd);
            TextureMTL* t = Tex(src);
            EnsureBlit(c);
            const uint32_t w = region->texture.width ? region->texture.width : t->width;
            const uint32_t h = region->texture.height ? region->texture.height : t->height;
            const uint32_t d = region->texture.depth ? region->texture.depth : 1;
            const uint32_t block = TextureBlockSize(t->format);
            const uint32_t rowLength = region->bufferRowLength ? region->bufferRowLength : w;
            const uint32_t pitch = ((rowLength + block - 1) / block) * t->texelSize;
            const uint32_t imgHeight = region->bufferImageHeight ? region->bufferImageHeight : h;
            const uint32_t rows = (imgHeight + block - 1) / block;
            MTLOrigin origin = MTLOriginMake(region->texture.x, region->texture.y, region->texture.z);
            [c->blitEnc copyFromTexture:t->texture
                            sourceSlice:region->texture.baseLayer
                            sourceLevel:region->texture.mip
                           sourceOrigin:origin
                             sourceSize:MTLSizeMake(w, h, d)
                               toBuffer:Buf(dst)->buffer
                      destinationOffset:region->bufferOffset
                 destinationBytesPerRow:pitch
               destinationBytesPerImage:(NSUInteger)pitch * rows];
        }

        void VRI_CALL CmdBeginDebugGroup(VriCommandBuffer* cmd, const char* name)
        {
            @autoreleasepool
            {
                CommandBufferMTL* c = CB(cmd);
                NSString* s = [NSString stringWithUTF8String:name ? name : ""];
                if (c->renderEnc)       [c->renderEnc pushDebugGroup:s];
                else if (c->computeEnc) [c->computeEnc pushDebugGroup:s];
                else if (c->blitEnc)    [c->blitEnc pushDebugGroup:s];
                else if (c->cmd)        [c->cmd pushDebugGroup:s];
            }
        }
        void VRI_CALL CmdEndDebugGroup(VriCommandBuffer* cmd)
        {
            CommandBufferMTL* c = CB(cmd);
            if (c->renderEnc)       [c->renderEnc popDebugGroup];
            else if (c->computeEnc) [c->computeEnc popDebugGroup];
            else if (c->blitEnc)    [c->blitEnc popDebugGroup];
            else if (c->cmd)        [c->cmd popDebugGroup];
        }

        // ---- submission ----------------------------------------------------
        VriResult VRI_CALL QueueSubmit(VriQueue* queue, const VriQueueSubmitDesc* submit)
        {
            if (!queue || !core::ValidSubmitPointers(submit))
                return VriResult_InvalidArgument;
            @autoreleasepool
            {
                QueueMTL* q = Q(queue);
                for (uint32_t i = 0; i < submit->waitFenceNum; ++i)
                    if (Fen(submit->waitFences[i].fence)->device != q->device)
                        return VriResult_InvalidArgument;
                for (uint32_t i = 0; i < submit->signalFenceNum; ++i)
                    if (Fen(submit->signalFences[i].fence)->device != q->device)
                        return VriResult_InvalidArgument;
                for (uint32_t i = 0; i < submit->commandBufferNum; ++i)
                    if (CB(submit->commandBuffers[i])->device != q->device || !CB(submit->commandBuffers[i])->cmd)
                        return VriResult_InvalidArgument;
                // Wait fences must gate the queue BEFORE the work runs. Encoders are already
                // closed by submit time, so a wait can't be prepended onto the work command
                // buffers; commit a tiny wait-only buffer first (queue executes in commit order).
                if (submit->waitFenceNum > 0)
                {
                    id<MTLCommandBuffer> wb = [q->queue commandBuffer];
                    for (uint32_t i = 0; i < submit->waitFenceNum; ++i)
                        [wb encodeWaitForEvent:Fen(submit->waitFences[i].fence)->event value:submit->waitFences[i].value];
                    [wb commit];
                }
                // Resolve native encoder samples before making the submission's completion visible.
                // The caller retains command allocators and readback buffers until the fence signals.
                std::vector<std::pair<CommandBufferMTL*, id<MTLCommandBuffer>>> timingCommands;
                for (uint32_t i = 0; i < submit->commandBufferNum; ++i)
                {
                    auto* c = CB(submit->commandBuffers[i]);
                    if (!c->timestampResolves.empty()) timingCommands.push_back({c, [c->cmd retain]});
                }
                std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> deferredSignals;
                if (!timingCommands.empty())
                    for (uint32_t f = 0; f < submit->signalFenceNum; ++f)
                    {
                        id<MTLSharedEvent> ev = Fen(submit->signalFences[f].fence)->event;
                        [ev retain];
                        deferredSignals.push_back({ev, submit->signalFences[f].value});
                    }

                for (uint32_t i = 0; i < submit->commandBufferNum; ++i)
                {
                    CommandBufferMTL* c = CB(submit->commandBuffers[i]);
                    if (!c->cmd) continue;
                    const bool last = (i + 1 == submit->commandBufferNum);
                    if (last && !timingCommands.empty())
                    {
                        // Resolve timestamps, then CPU-signal the fences (GPU waiters release too).
                        [c->cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                            @autoreleasepool
                            {
                                for (const auto& timing : timingCommands)
                                {
                                    ResolveTimestampRanges(timing.first, timing.second);
                                    [timing.second release];
                                }
                                for (const std::pair<id<MTLSharedEvent>, uint64_t>& s : deferredSignals)
                                {
                                    s.first.signaledValue = s.second;
                                    [s.first release];
                                }
                            }
                        }];
                    }
                    else if (last)
                    {
                        // Signal all fences on the last command buffer (after its GPU work completes).
                        for (uint32_t f = 0; f < submit->signalFenceNum; ++f)
                            [c->cmd encodeSignalEvent:Fen(submit->signalFences[f].fence)->event value:submit->signalFences[f].value];
                    }
                    [c->cmd commit];
                    [c->cmd release];
                    c->cmd = nil;
                }
                // No command buffers but signal requested: signal via an empty buffer.
                if (submit->commandBufferNum == 0 && submit->signalFenceNum > 0)
                {
                    id<MTLCommandBuffer> sb = [q->queue commandBuffer];
                    for (uint32_t f = 0; f < submit->signalFenceNum; ++f)
                        [sb encodeSignalEvent:Fen(submit->signalFences[f].fence)->event value:submit->signalFences[f].value];
                    [sb commit];
                }
            }
            return VriResult_Success;
        }

        VriResult VRI_CALL QueueWaitIdle(VriQueue* queue)
        {
            if (!queue)
                return VriResult_InvalidArgument;
            @autoreleasepool
            {
                id<MTLCommandBuffer> command = [Q(queue)->queue commandBuffer];
                if (!command)
                    return VriResult_Failure;
                [command commit];
                [command waitUntilCompleted];
                if (command.status == MTLCommandBufferStatusError)
                {
                    Q(queue)->device->ReportError([[command.error localizedDescription] UTF8String]);
                    return VriResult_Failure;
                }
            }
            return VriResult_Success;
        }
        VriResult VRI_CALL DeviceWaitIdle(VriDevice* device)
        {
            if (!device)
                return VriResult_InvalidArgument;
            for (uint32_t type = 0; type < VriQueueType_Count; ++type)
            {
                const VriResult status =
                    QueueWaitIdle(ToHandle(Dev(device)->GetQueue(static_cast<VriQueueType>(type))));
                if (status != VriResult_Success)
                    return status;
            }
            return VriResult_Success;
        }
        // Was a no-op. It records the label against the tracked object, which is what makes an
        // EnumerateObjects listing readable - without it every row is a pointer and a size. Every
        // backend object struct begins with its owning device, which is what lets one entry point
        // name any of them without a per-type dispatch table.
        void VRI_CALL SetDebugName(void* object, const char* name)
        {
            if (object == nullptr)
                return;
            DeviceMTL* d = *reinterpret_cast<DeviceMTL**>(object);
            if (d != nullptr)
                d->Objects().SetName(object, name);
        }

        VriResult VRI_CALL EnumerateObjects(const VriDevice* device, uint32_t* count, VriObjectInfo* out)
        {
            if (device == nullptr)
                return VriResult_InvalidArgument;
            return Dev(const_cast<VriDevice*>(device))->Objects().Snapshot(count, out);
        }


        VriCoreInterface MakeTable()
        {
            VriCoreInterface t = {};
            t.GetDeviceDesc = GetDeviceDesc;
            t.GetFormatSupport = GetFormatSupport;
            t.GetQueue = GetQueue;
            t.CreateCommandAllocator = CreateCommandAllocator;
            t.ResetCommandAllocator = ResetCommandAllocator;
            t.DestroyCommandAllocator = DestroyCommandAllocator;
            t.CreateCommandBuffer = CreateCommandBuffer;
            t.BeginCommandBuffer = BeginCommandBuffer;
            t.EndCommandBuffer = EndCommandBuffer;
            t.CreateBuffer = CreateBuffer;
            t.DestroyBuffer = DestroyBuffer;
            t.MapBuffer = MapBuffer;
            t.UnmapBuffer = UnmapBuffer;
            t.GetBufferDeviceAddress = GetBufferDeviceAddress;
            t.CreateTexture = CreateTexture;
            t.DestroyTexture = DestroyTexture;
            t.GetBufferMemoryDesc = GetBufferMemoryDesc;
            t.GetTextureMemoryDesc = GetTextureMemoryDesc;
            t.AllocateMemory = AllocateMemory;
            t.FreeMemory = FreeMemory;
            t.BindBufferMemory = BindBufferMemory;
            t.BindTextureMemory = BindTextureMemory;
            t.CreateBufferView = CreateBufferView;
            t.CreateTextureView = CreateTextureView;
            t.CreateSampler = CreateSampler;
            t.DestroyDescriptor = DestroyDescriptor;
            t.CreatePipelineLayout = CreatePipelineLayout;
            t.DestroyPipelineLayout = DestroyPipelineLayout;
            t.CreateGraphicsPipeline = CreateGraphicsPipeline;
            t.CreateComputePipeline = CreateComputePipeline;
            t.DestroyPipeline = DestroyPipeline;
            t.CreateDescriptorPool = CreateDescriptorPool;
            t.ResetDescriptorPool = ResetDescriptorPool;
            t.DestroyDescriptorPool = DestroyDescriptorPool;
            t.AllocateDescriptorSets = AllocateDescriptorSets;
            t.UpdateDescriptorRanges = UpdateDescriptorRanges;
            t.CreateFence = CreateFence;
            t.DestroyFence = DestroyFence;
            t.GetFenceValue = GetFenceValue;
            t.Wait = Wait;
            t.WaitForFence                = WaitForFence;
            t.MapBufferAsync              = MapBufferAsync;
            t.CmdBeginRendering = CmdBeginRendering;
            t.CmdEndRendering = CmdEndRendering;
            t.CmdSetViewports = CmdSetViewports;
            t.CmdSetScissors = CmdSetScissors;
            t.CmdSetPipelineLayout = CmdSetPipelineLayout;
            t.CmdSetPipeline = CmdSetPipeline;
            t.CmdSetDescriptorSet = CmdSetDescriptorSet;
            t.CmdSetConstants = CmdSetConstants;
            t.CmdSetVertexBuffers = CmdSetVertexBuffers;
            t.CmdSetIndexBuffer = CmdSetIndexBuffer;
            t.CmdDraw = CmdDraw;
            t.CmdDrawIndexed = CmdDrawIndexed;
            t.CmdDrawIndirect = CmdDrawIndirect;
            t.CmdDrawIndexedIndirect      = CmdDrawIndexedIndirect;
            t.CmdDrawIndirectCount        = CmdDrawIndirectCount;
            t.CmdDrawIndexedIndirectCount = CmdDrawIndexedIndirectCount;
            t.CmdDispatch = CmdDispatch;
            t.CmdDispatchIndirect = CmdDispatchIndirect;
            t.CmdBarrier = CmdBarrier;
            t.CmdCopyBuffer = CmdCopyBuffer;
            t.CmdCopyTexture = CmdCopyTexture;
            t.CmdUploadBufferToTexture = CmdUploadBufferToTexture;
            t.CmdReadbackTextureToBuffer = CmdReadbackTextureToBuffer;
            t.CmdBeginDebugGroup = CmdBeginDebugGroup;
            t.CmdEndDebugGroup = CmdEndDebugGroup;
            t.QueueSubmit = QueueSubmit;
            t.QueueWaitIdle = QueueWaitIdle;
            t.DeviceWaitIdle = DeviceWaitIdle;
            t.SetDebugName          = SetDebugName;
            t.EnumerateObjects = EnumerateObjects;
            t.GetVideoMemoryInfo    = GetVideoMemoryInfo;
            t.CmdClearStorageBuffer  = CmdClearStorageBuffer;
            t.CmdClearStorageTexture = CmdClearStorageTexture;
            return t;
        }

        VriResult VRI_CALL GetDeviceNativeHandles(const VriDevice* device, VriDeviceNativeHandles* out)
        {
            if (!device || !out) return VriResult_InvalidArgument;
            const DeviceMTL* d = Dev(device);
            *out = {};
            out->api = VriGraphicsAPI_Metal;
            out->u.metal.device = d->Device();
            out->u.metal.commandQueue = d->Queue();
            return VriResult_Success;
        }

        void* VRI_CALL GetQueueNativeHandle(const VriQueue* queue)
        {
            return queue ? reinterpret_cast<const QueueMTL*>(queue)->queue : nullptr;
        }

        void* VRI_CALL GetTextureNativeHandle(const VriTexture* texture)
        {
            return texture ? reinterpret_cast<const TextureMTL*>(texture)->texture : nullptr;
        }

        void* VRI_CALL GetBufferNativeHandle(const VriBuffer* buffer)
        {
            return buffer ? reinterpret_cast<const BufferMTL*>(buffer)->buffer : nullptr;
        }

        VriResult VRI_CALL WrapTexture(VriDevice* device, const VriWrapTextureDesc* desc, VriTexture** out)
        {
            if (!device || !desc || !desc->nativeTexture || !out) return VriResult_InvalidArgument;
            DeviceMTL* d = Dev(device);
            id<MTLTexture> native = static_cast<id<MTLTexture>>(desc->nativeTexture);
            const auto& requested = desc->desc;
            // A 2D texture, or a 2D array whose layers match (an OpenXR swapchain holding both
            // eyes), single-sampled and without mips, on this device and in the requested format.
            const uint32_t layers = requested.layerNum ? requested.layerNum : 1u;
            const bool shapeMatches =
                (requested.type == VriTextureType_2D && layers == 1 && native.textureType == MTLTextureType2D) ||
                (requested.type == VriTextureType_2DArray && native.textureType == MTLTextureType2DArray &&
                 native.arrayLength == layers);
            if (native.device != d->Device() || native.pixelFormat != ToMtlFormat(requested.format) ||
                native.width != requested.width || native.height != requested.height || !shapeMatches ||
                (requested.mipNum && requested.mipNum != 1) || (requested.sampleNum && requested.sampleNum != 1))
                return VriResult_InvalidArgument;
            auto* t = new TextureMTL {};
            t->device = d;
            t->texture = native;
            t->format = requested.format;
            t->mtlFormat = native.pixelFormat;
            t->type = requested.type;
            t->width = requested.width;
            t->height = requested.height;
            t->depth = 1;
            t->mipNum = 1;
            t->layerNum = layers;
            t->sampleNum = 1;
            t->texelSize = TexelSize(requested.format);
            t->owned = false;
            *out = ToHandle(t);
            return VriResult_Success;
        }

        const VriInteropInterface g_interopMTL = {
            GetDeviceNativeHandles, GetQueueNativeHandle, GetTextureNativeHandle, GetBufferNativeHandle, WrapTexture
        };

        const VriCoreInterface g_coreMTL = MakeTable();
    } // namespace

    const VriCoreInterface* GetCoreInterfaceMTL() { return &g_coreMTL; }
    const VriInteropInterface* GetInteropInterfaceMTL() { return &g_interopMTL; }
} // namespace vri::mtl
