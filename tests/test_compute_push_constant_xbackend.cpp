// Compute push constants on every backend with compute. Three cases:
//   - direct: a compute shader writes out[i] = i + base, with base in a push constant.
//   - indirect: a first compute shader writes the dispatch arguments {groupCountX, 1, 1},
//     with groupCountX in its push constant; the fill shader then runs through
//     CmdDispatchIndirect on those arguments and covers groupCountX * 64 elements.
//   - partial: the push block {uint2 baseScale; uint bias} is set whole, then only its first
//     4 bytes. baseScale.x takes the new value; baseScale.y and bias keep theirs. The 4-byte
//     update ends inside baseScale, so a backend that uploads that member straight from the
//     caller's data reads past the 4 bytes it was given.
// The OpenGL backend once collected push-constant members only for graphics pipelines, so
// CmdSetConstants did nothing on a compute pipeline: base read 0 and the indirect dispatch
// ran zero groups. The indirect case also needs GL's dispatch barrier to make the
// shader-written arguments visible to the indirect command (GL_COMMAND_BARRIER_BIT); a
// driver that already orders the two passes may not show that omission. Two more cases, on
// OpenGL only, check the errors CmdSetConstants reports.
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <cstdint>
#include <string>

#include "shaders/tests/compute_dispatch_args_dxbc.h" // g_computeDispatchArgsDxbcCS (Direct3D 12)
#include "shaders/tests/compute_dispatch_args_spv.h"  // g_computeDispatchArgsSpv    (Vulkan / OpenGL / Metal)
#include "shaders/tests/compute_dispatch_args_wgsl.h" // g_computeDispatchArgsWgsl   (WebGPU)
#include "shaders/tests/compute_push_dxbc.h"          // g_computePushDxbcCS         (Direct3D 12)
#include "shaders/tests/compute_push_partial_dxbc.h"  // g_computePushPartialDxbcCS  (Direct3D 12)
#include "shaders/tests/compute_push_partial_spv.h"   // g_computePushPartialSpv     (Vulkan / OpenGL / Metal)
#include "shaders/tests/compute_push_partial_wgsl.h"  // g_computePushPartialWgsl    (WebGPU)
#include "shaders/tests/compute_push_spv.h"           // g_computePushSpv            (Vulkan / OpenGL / Metal)
#include "shaders/tests/compute_push_wgsl.h"          // g_computePushWgsl           (WebGPU)

namespace
{
    constexpr uint32_t kGroupSize  = 64;
    constexpr uint32_t kGroupCount = 4; // indirect case: written by the arguments shader
    constexpr uint32_t kBase       = 1000;
    // Partial case: the whole block {baseScale = {1000, 2}, bias = 30}, then {5000} in the first 4 bytes.
    // The update reads from kPartialUpdate; its later values are what an over-read would upload.
    constexpr uint32_t kPartialFull[3]   = {1000, 2, 30};
    constexpr uint32_t kPartialUpdate[3] = {5000, 7, 9};

    enum class Case
    {
        Direct,
        Indirect,
        Partial,
    };

    struct Backend
    {
        VriGraphicsAPI api;
        const void*    fill;
        size_t         fillSize;
        const void*    args;
        size_t         argsSize;
        const void*    partial;
        size_t         partialSize;
        const char*    name;
    };

    struct Probe
    {
        bool        ran        = false; // device created
        bool        hasCompute = false;
        bool        ok         = false; // every element read back as expected
        int         errors     = 0;     // Error-severity messages from the device
        std::string firstMismatch;
    };

    void VRI_CALL CountErrors(void* userArg, VriMessageSeverity severity, const char* /*message*/)
    {
        if (severity == VriMessageSeverity_Error)
            ++*static_cast<int*>(userArg);
    }

    uint32_t Expected(Case kind, uint32_t i)
    {
        if (kind == Case::Partial)
            return i * kPartialFull[1] + kPartialUpdate[0] + kPartialFull[2];
        return i + kBase;
    }

    VriBuffer* MakeBuffer(const VriCoreInterface& c,
                          VriDevice*              dev,
                          uint64_t                size,
                          VriBufferUsageFlags     usage,
                          VriMemoryLocation       location)
    {
        VriBufferDesc bd {};
        bd.size           = size;
        bd.usage          = usage;
        bd.memoryLocation = location;
        VriBuffer* buffer = nullptr;
        REQUIRE(c.CreateBuffer(dev, &bd, &buffer) == VriResult_Success);
        return buffer;
    }

    VriPipeline* MakePipeline(const VriCoreInterface& c,
                              VriDevice*              dev,
                              VriPipelineLayout*      layout,
                              const void*             shader,
                              size_t                  shaderSize)
    {
        VriComputePipelineDesc cpd {};
        cpd.pipelineLayout        = layout;
        cpd.shader.stage          = VriShaderStage_Compute;
        cpd.shader.bytecode       = shader;
        cpd.shader.bytecodeSize   = shaderSize;
        cpd.shader.entryPointName = "computeMain";
        VriPipeline* pipeline     = nullptr;
        REQUIRE(c.CreateComputePipeline(dev, &cpd, &pipeline) == VriResult_Success);
        return pipeline;
    }

    void BufferBarrier(const VriCoreInterface& c,
                       VriCommandBuffer*       cmd,
                       VriBuffer*              buffer,
                       VriAccessFlags          afterAccess,
                       VriPipelineStageFlags   afterStages)
    {
        VriBufferBarrierDesc bb {};
        bb.buffer        = buffer;
        bb.before.access = VriAccess_ShaderResourceStorageWrite;
        bb.before.stages = VriPipelineStage_ComputeShader;
        bb.after.access  = afterAccess;
        bb.after.stages  = afterStages;
        VriBarrierGroupDesc g {};
        g.buffers   = &bb;
        g.bufferNum = 1;
        c.CmdBarrier(cmd, &g);
    }

    Probe Run(const Backend& b, Case kind)
    {
        Probe                p;
        const bool           indirect = kind == Case::Indirect;
        VriCallbackInterface cb {};
        cb.userArg                = &p.errors;
        cb.MessageCallback        = CountErrors;
        VriDeviceCreationDesc dc  = vriDefaultDeviceCreationDesc();
        dc.coordinates.clipSpaceY = VriClipSpaceY_Up;
        dc.graphicsAPI            = b.api;
        dc.enableValidation       = VRI_TRUE;
        dc.bestEffort             = VRI_TRUE;
        dc.callbackInterface      = &cb;
        VriDevice* dev            = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
            return p;
        p.ran = true;

        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
        p.hasCompute = c.GetDeviceDesc(dev)->hasComputeShader != VRI_FALSE;
        if (!p.hasCompute)
        {
            vriDestroyDevice(dev);
            return p;
        }
        VriQueue* queue = nullptr;
        REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &queue) == VriResult_Success);

        const uint32_t count   = indirect ? kGroupCount * kGroupSize : kGroupSize;
        const uint64_t bytes   = uint64_t(count) * sizeof(uint32_t);
        VriBuffer*     storage = MakeBuffer(
            c, dev, bytes, VriBufferUsage_StorageBuffer | VriBufferUsage_TransferSrc, VriMemoryLocation_Device);
        VriBuffer* readback  = MakeBuffer(c, dev, bytes, VriBufferUsage_TransferDst, VriMemoryLocation_HostReadback);
        VriBuffer* arguments = nullptr;
        if (indirect)
            arguments = MakeBuffer(c,
                                   dev,
                                   3 * sizeof(uint32_t),
                                   VriBufferUsage_StorageBuffer | VriBufferUsage_IndirectBuffer,
                                   VriMemoryLocation_Device);

        // One layout for the case's shaders: set 0 binding 0 = storage buffer, plus the push block.
        VriDescriptorRangeDesc range {};
        range.baseRegister   = 0;
        range.descriptorNum  = 1;
        range.descriptorType = VriDescriptorType_StorageBuffer;
        range.shaderStages   = VriShaderStage_Compute;
        VriDescriptorSetDesc setDesc {};
        setDesc.registerSpace = 0;
        setDesc.ranges        = &range;
        setDesc.rangeNum      = 1;
        VriPushConstantDesc pcd {};
        pcd.baseRegister = 0;
        pcd.size         = kind == Case::Partial ? sizeof(kPartialFull) : sizeof(uint32_t);
        pcd.shaderStages = VriShaderStage_Compute;
        VriPipelineLayoutDesc ld {};
        ld.descriptorSets         = &setDesc;
        ld.descriptorSetNum       = 1;
        ld.pushConstants          = &pcd;
        ld.pushConstantNum        = 1;
        ld.shaderStages           = VriShaderStage_Compute;
        VriPipelineLayout* layout = nullptr;
        REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);

        VriPipeline* fill = kind == Case::Partial ? MakePipeline(c, dev, layout, b.partial, b.partialSize) :
                                                    MakePipeline(c, dev, layout, b.fill, b.fillSize);
        VriPipeline* args = indirect ? MakePipeline(c, dev, layout, b.args, b.argsSize) : nullptr;

        VriDescriptorPoolDesc pdsc {};
        pdsc.descriptorSetMaxNum = 2;
        pdsc.storageBufferMaxNum = 2;
        VriDescriptorPool* pool  = nullptr;
        REQUIRE(c.CreateDescriptorPool(dev, &pdsc, &pool) == VriResult_Success);
        auto makeSet = [&](VriBuffer* buffer, uint64_t size, VriDescriptor** view) {
            VriDescriptorSet* set = nullptr;
            REQUIRE(c.AllocateDescriptorSets(pool, layout, 0, &set, 1) == VriResult_Success);
            VriBufferViewDesc bv {};
            bv.buffer   = buffer;
            bv.viewType = VriDescriptorType_StorageBuffer;
            bv.offset   = 0;
            bv.size     = size;
            REQUIRE(c.CreateBufferView(dev, &bv, view) == VriResult_Success);
            const VriDescriptor*         descs[1] = {*view};
            VriDescriptorRangeUpdateDesc upd {};
            upd.descriptors    = descs;
            upd.descriptorNum  = 1;
            upd.baseDescriptor = 0;
            c.UpdateDescriptorRanges(set, 0, 1, &upd);
            return set;
        };
        VriDescriptor*    storageView = nullptr;
        VriDescriptor*    argsView    = nullptr;
        VriDescriptorSet* storageSet  = makeSet(storage, bytes, &storageView);
        VriDescriptorSet* argsSet     = indirect ? makeSet(arguments, 3 * sizeof(uint32_t), &argsView) : nullptr;

        VriCommandAllocator* alloc = nullptr;
        REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
        VriCommandBuffer* cmd = nullptr;
        REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);
        VriFence* fence = nullptr;
        REQUIRE(c.CreateFence(dev, 0, &fence) == VriResult_Success);

        REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
        if (indirect)
        {
            c.CmdSetPipeline(cmd, args);
            c.CmdSetPipelineLayout(cmd, layout);
            c.CmdSetDescriptorSet(cmd, 0, argsSet);
            const uint32_t groupCount = kGroupCount;
            c.CmdSetConstants(cmd, 0, &groupCount, sizeof(groupCount));
            VriDispatchDesc one {};
            one.x = 1;
            one.y = 1;
            one.z = 1;
            c.CmdDispatch(cmd, &one);
            BufferBarrier(c, cmd, arguments, VriAccess_IndirectBufferRead, VriPipelineStage_DrawIndirect);
        }
        c.CmdSetPipeline(cmd, fill);
        c.CmdSetPipelineLayout(cmd, layout);
        c.CmdSetDescriptorSet(cmd, 0, storageSet);
        if (kind == Case::Partial)
        {
            c.CmdSetConstants(cmd, 0, kPartialFull, sizeof(kPartialFull));
            c.CmdSetConstants(cmd, 0, kPartialUpdate, sizeof(uint32_t));
        }
        else
        {
            const uint32_t base = kBase;
            c.CmdSetConstants(cmd, 0, &base, sizeof(base));
        }
        if (indirect)
        {
            c.CmdDispatchIndirect(cmd, arguments, 0);
        }
        else
        {
            VriDispatchDesc one {};
            one.x = 1;
            one.y = 1;
            one.z = 1;
            c.CmdDispatch(cmd, &one);
        }
        BufferBarrier(c, cmd, storage, VriAccess_CopySourceRead, VriPipelineStage_Transfer);
        VriBufferCopyDesc copy {};
        copy.size = bytes;
        c.CmdCopyBuffer(cmd, readback, storage, &copy);
        REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);

        VriFenceSubmitDesc signal {};
        signal.fence = fence;
        signal.value = 1;
        VriQueueSubmitDesc submit {};
        submit.commandBuffers   = &cmd;
        submit.commandBufferNum = 1;
        submit.signalFences     = &signal;
        submit.signalFenceNum   = 1;
        c.QueueSubmit(queue, &submit);
        c.Wait(fence, 1);

        const uint32_t* values = static_cast<const uint32_t*>(c.MapBuffer(readback, 0, bytes));
        REQUIRE(values != nullptr);
        p.ok = true;
        for (uint32_t i = 0; i < count; ++i)
            if (values[i] != Expected(kind, i))
            {
                p.ok            = false;
                p.firstMismatch = "out[" + std::to_string(i) + "] = " + std::to_string(values[i]) + ", expected " +
                                  std::to_string(Expected(kind, i));
                break;
            }
        c.UnmapBuffer(readback);

        c.DeviceWaitIdle(dev);
        c.DestroyFence(fence);
        c.DestroyCommandAllocator(alloc);
        c.DestroyDescriptor(storageView);
        if (argsView)
            c.DestroyDescriptor(argsView);
        c.DestroyDescriptorPool(pool);
        c.DestroyPipeline(fill);
        if (args)
            c.DestroyPipeline(args);
        c.DestroyPipelineLayout(layout);
        c.DestroyBuffer(storage);
        c.DestroyBuffer(readback);
        if (arguments)
            c.DestroyBuffer(arguments);
        vriDestroyDevice(dev);
        return p;
    }

    void RunAll(Case kind)
    {
        const Backend backends[] = {
            {VriGraphicsAPI_Vulkan,
             g_computePushSpv,
             sizeof(g_computePushSpv),
             g_computeDispatchArgsSpv,
             sizeof(g_computeDispatchArgsSpv),
             g_computePushPartialSpv,
             sizeof(g_computePushPartialSpv),
             "Vulkan"},
            {VriGraphicsAPI_D3D12,
             g_computePushDxbcCS,
             sizeof(g_computePushDxbcCS),
             g_computeDispatchArgsDxbcCS,
             sizeof(g_computeDispatchArgsDxbcCS),
             g_computePushPartialDxbcCS,
             sizeof(g_computePushPartialDxbcCS),
             "D3D12"},
            {VriGraphicsAPI_Metal,
             g_computePushSpv,
             sizeof(g_computePushSpv),
             g_computeDispatchArgsSpv,
             sizeof(g_computeDispatchArgsSpv),
             g_computePushPartialSpv,
             sizeof(g_computePushPartialSpv),
             "Metal"},
            {VriGraphicsAPI_WebGPU,
             g_computePushWgsl,
             sizeof(g_computePushWgsl),
             g_computeDispatchArgsWgsl,
             sizeof(g_computeDispatchArgsWgsl),
             g_computePushPartialWgsl,
             sizeof(g_computePushPartialWgsl),
             "WebGPU"},
            {VriGraphicsAPI_OpenGL,
             g_computePushSpv,
             sizeof(g_computePushSpv),
             g_computeDispatchArgsSpv,
             sizeof(g_computeDispatchArgsSpv),
             g_computePushPartialSpv,
             sizeof(g_computePushPartialSpv),
             "OpenGL"},
        };
        for (const Backend& b : backends)
        {
            const Probe p      = Run(b, kind);
            std::string result = "ok";
            if (!p.ran)
                result = "unavailable - skipped";
            else if (!p.hasCompute)
                result = "no compute - skipped";
            else if (!p.ok)
                result = p.firstMismatch;
            std::string caseName = " direct dispatch: ";
            if (kind == Case::Indirect)
                caseName = " indirect dispatch: ";
            else if (kind == Case::Partial)
                caseName = " partial update: ";
            const std::string label = std::string(b.name) + caseName + result;
            MESSAGE(label);
            if (p.ran && p.hasCompute)
            {
                CHECK(p.ok);
                CHECK(p.errors == 0);
            }
        }
    }
} // namespace

TEST_CASE("compute push constants: a compute shader reads its push constant (out[i] = i + base)")
{
    RunAll(Case::Direct);
}

TEST_CASE("compute push constants: shader-written arguments drive an indirect dispatch") { RunAll(Case::Indirect); }

TEST_CASE("compute push constants: a partial update keeps the bytes it does not cover") { RunAll(Case::Partial); }

// OpenGL reports the push constants it cannot set:
//   - before any pipeline in a recording. GL sets push constants on the bound pipeline's program, and a
//     command buffer starts each recording with nothing bound: the pipeline from its previous
//     recording, here destroyed in between, must neither receive the values nor hide the missing bind.
//   - more bytes than the pipeline layout declares for push constants.
TEST_CASE("compute push constants: OpenGL reports push constants it cannot set")
{
    int                  errors = 0;
    VriCallbackInterface cb {};
    cb.userArg                = &errors;
    cb.MessageCallback        = CountErrors;
    VriDeviceCreationDesc dc  = vriDefaultDeviceCreationDesc();
    dc.coordinates.clipSpaceY = VriClipSpaceY_Up;
    dc.graphicsAPI            = VriGraphicsAPI_OpenGL;
    dc.enableValidation       = VRI_TRUE;
    dc.bestEffort             = VRI_TRUE;
    dc.callbackInterface      = &cb;
    VriDevice* dev            = nullptr;
    if (vriCreateDevice(&dc, &dev) != VriResult_Success)
    {
        MESSAGE("OpenGL unavailable - skipped");
        return;
    }
    VriCoreInterface c {};
    REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
    if (c.GetDeviceDesc(dev)->hasComputeShader == VRI_FALSE)
    {
        MESSAGE("OpenGL has no compute - skipped");
        vriDestroyDevice(dev);
        return;
    }

    VriDescriptorRangeDesc range {};
    range.descriptorNum  = 1;
    range.descriptorType = VriDescriptorType_StorageBuffer;
    range.shaderStages   = VriShaderStage_Compute;
    VriDescriptorSetDesc setDesc {};
    setDesc.ranges   = &range;
    setDesc.rangeNum = 1;
    VriPushConstantDesc pcd {};
    pcd.size         = sizeof(uint32_t);
    pcd.shaderStages = VriShaderStage_Compute;
    VriPipelineLayoutDesc ld {};
    ld.descriptorSets         = &setDesc;
    ld.descriptorSetNum       = 1;
    ld.pushConstants          = &pcd;
    ld.pushConstantNum        = 1;
    ld.shaderStages           = VriShaderStage_Compute;
    VriPipelineLayout* layout = nullptr;
    REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);
    VriPipeline* pipeline = MakePipeline(c, dev, layout, g_computePushSpv, sizeof(g_computePushSpv));

    VriCommandAllocator* alloc = nullptr;
    REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
    VriCommandBuffer* cmd = nullptr;
    REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);
    const uint32_t base = kBase;

    REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
    c.CmdSetPipeline(cmd, pipeline);
    c.CmdSetPipelineLayout(cmd, layout);
    c.CmdSetConstants(cmd, 0, &base, sizeof(base));
    REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);
    CHECK(errors == 0);
    c.DeviceWaitIdle(dev);
    c.DestroyPipeline(pipeline);

    REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
    c.CmdSetPipelineLayout(cmd, layout);
    c.CmdSetConstants(cmd, 0, &base, sizeof(base));
    REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);
    CHECK(errors == 1);

    // The layout declares 4 bytes; 8 is refused.
    pipeline                   = MakePipeline(c, dev, layout, g_computePushSpv, sizeof(g_computePushSpv));
    const uint32_t tooLarge[2] = {kBase, kBase};
    REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
    c.CmdSetPipeline(cmd, pipeline);
    c.CmdSetPipelineLayout(cmd, layout);
    c.CmdSetConstants(cmd, 0, tooLarge, sizeof(tooLarge));
    REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);
    CHECK(errors == 2);

    c.DeviceWaitIdle(dev);
    c.DestroyPipeline(pipeline);
    c.DestroyCommandAllocator(alloc);
    c.DestroyPipelineLayout(layout);
    vriDestroyDevice(dev);
}
