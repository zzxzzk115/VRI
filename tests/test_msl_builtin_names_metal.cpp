#include <doctest/doctest.h>
#include <vri/vri.h>

#include <cstring>
#include <limits>

#include "shaders/tests/msl_builtin_names_spv.h"

TEST_CASE("Metal compiles SPIR-V functions named after Metal standard library functions")
{
    VriDeviceCreationDesc dc = vriDefaultDeviceCreationDesc();
    dc.graphicsAPI           = VriGraphicsAPI_Metal;
    dc.enableValidation      = VRI_TRUE;
    VriDevice* dev           = nullptr;
    if (vriCreateDevice(&dc, &dev) != VriResult_Success)
    {
        MESSAGE("Metal unavailable - skipped");
        return;
    }
    VriCoreInterface c {};
    REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
    VriQueue* queue = nullptr;
    REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &queue) == VriResult_Success);

    VriBufferDesc bd {};
    bd.size           = 16;
    bd.usage          = VriBufferUsage_StorageBuffer;
    bd.memoryLocation = VriMemoryLocation_HostUpload;
    VriBuffer* input  = nullptr;
    REQUIRE(c.CreateBuffer(dev, &bd, &input) == VriResult_Success);
    const float values[4] {1.f,
                           std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN(),
                           -std::numeric_limits<float>::infinity()};
    void*       mapped = c.MapBuffer(input, 0, sizeof(values));
    REQUIRE(mapped);
    std::memcpy(mapped, values, sizeof(values));
    c.UnmapBuffer(input);
    bd.size           = 8 * sizeof(uint32_t);
    bd.usage          = VriBufferUsage_StorageBuffer;
    bd.memoryLocation = VriMemoryLocation_HostReadback;
    VriBuffer* output = nullptr;
    REQUIRE(c.CreateBuffer(dev, &bd, &output) == VriResult_Success);

    VriDescriptorRangeDesc ranges[2] {};
    for (unsigned i = 0; i < 2; ++i)
    {
        ranges[i].baseRegister   = i;
        ranges[i].descriptorNum  = 1;
        ranges[i].descriptorType = i ? VriDescriptorType_StorageBuffer : VriDescriptorType_StructuredBuffer;
        ranges[i].shaderStages   = VriShaderStage_Compute;
    }
    VriDescriptorSetDesc set {};
    set.ranges   = ranges;
    set.rangeNum = 2;
    VriPipelineLayoutDesc ld {};
    ld.descriptorSets         = &set;
    ld.descriptorSetNum       = 1;
    VriPipelineLayout* layout = nullptr;
    REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);
    // Without renaming, SPIRV-Cross keeps the SPIR-V names and Metal rejects the ambiguous calls.
    VriComputePipelineDesc pd {};
    pd.pipelineLayout        = layout;
    pd.shader.stage          = VriShaderStage_Compute;
    pd.shader.bytecode       = g_mslBuiltinNamesSpv;
    pd.shader.bytecodeSize   = sizeof(g_mslBuiltinNamesSpv);
    pd.shader.entryPointName = "computeMain";
    VriPipeline* pipeline    = nullptr;
    REQUIRE(c.CreateComputePipeline(dev, &pd, &pipeline) == VriResult_Success);

    VriDescriptorPoolDesc poolDesc {};
    poolDesc.descriptorSetMaxNum    = 1;
    poolDesc.structuredBufferMaxNum = 1;
    poolDesc.storageBufferMaxNum    = 1;
    VriDescriptorPool* pool         = nullptr;
    REQUIRE(c.CreateDescriptorPool(dev, &poolDesc, &pool) == VriResult_Success);
    VriDescriptorSet* descriptors = nullptr;
    REQUIRE(c.AllocateDescriptorSets(pool, layout, 0, &descriptors, 1) == VriResult_Success);
    VriDescriptor* views[2] {};
    for (unsigned i = 0; i < 2; ++i)
    {
        VriBufferViewDesc view {};
        view.buffer   = i ? output : input;
        view.viewType = ranges[i].descriptorType;
        view.size     = i ? 8 * sizeof(uint32_t) : sizeof(values);
        REQUIRE(c.CreateBufferView(dev, &view, &views[i]) == VriResult_Success);
        const VriDescriptor*         descriptor = views[i];
        VriDescriptorRangeUpdateDesc update {};
        update.descriptors   = &descriptor;
        update.descriptorNum = 1;
        c.UpdateDescriptorRanges(descriptors, i, 1, &update);
    }

    VriCommandAllocator* allocator = nullptr;
    REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &allocator) == VriResult_Success);
    VriCommandBuffer* cmd = nullptr;
    REQUIRE(c.CreateCommandBuffer(allocator, &cmd) == VriResult_Success);
    VriFence* fence = nullptr;
    REQUIRE(c.CreateFence(dev, 0, &fence) == VriResult_Success);
    REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
    c.CmdSetPipelineLayout(cmd, layout);
    c.CmdSetPipeline(cmd, pipeline);
    c.CmdSetDescriptorSet(cmd, 0, descriptors);
    VriDispatchDesc dispatch {1, 1, 1};
    c.CmdDispatch(cmd, &dispatch);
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

    const auto* result = static_cast<const uint32_t*>(c.MapBuffer(output, 0, 8 * sizeof(uint32_t)));
    REQUIRE(result);
    for (unsigned i = 0; i < 8; ++i)
    {
        CAPTURE(i);
        CHECK(result[i] == (i % 4 == 0 ? 1u : 0u)); // only the first value is finite
    }
    c.UnmapBuffer(output);

    c.DeviceWaitIdle(dev);
    c.DestroyFence(fence);
    c.DestroyCommandAllocator(allocator);
    c.DestroyDescriptorPool(pool);
    for (auto* view : views)
        c.DestroyDescriptor(view);
    c.DestroyPipeline(pipeline);
    c.DestroyPipelineLayout(layout);
    c.DestroyBuffer(output);
    c.DestroyBuffer(input);
    vriDestroyDevice(dev);
}
