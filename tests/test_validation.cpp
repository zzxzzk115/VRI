// VRI Validation layer: misuse is reported through the message callback and the
// offending call is suppressed (not forwarded), so it can't crash the backend.
// Here CmdDraw is issued outside a render pass; the layer must flag it. Correct
// usage stays silent (proven by every other test running with validation on).
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <cstdint>
#include <string>
#include <vector>

namespace
{
    struct MsgState
    {
        int errors = 0;
    };
    void VRI_CALL OnMessage(void* userArg, VriMessageSeverity severity, const char* /*message*/)
    {
        if (severity == VriMessageSeverity_Error)
            static_cast<MsgState*>(userArg)->errors++;
    }

    // Create a validated device on the first available backend; returns nullptr if none.
    VriDevice* CreateAnyValidated(const VriCallbackInterface* cb)
    {
        const VriGraphicsAPI apis[] = {VriGraphicsAPI_Vulkan, VriGraphicsAPI_WebGPU, VriGraphicsAPI_OpenGL};
        for (VriGraphicsAPI api : apis)
        {
            VriDeviceCreationDesc dc  = vriDefaultDeviceCreationDesc();
            dc.coordinates.clipSpaceY = VriClipSpaceY_Up;
            dc.graphicsAPI            = api;
            dc.enableValidation       = VRI_TRUE;
            dc.bestEffort             = VRI_TRUE;
            dc.callbackInterface      = cb;
            VriDevice* dev            = nullptr;
            if (vriCreateDevice(&dc, &dev) == VriResult_Success)
                return dev;
        }
        return nullptr;
    }
} // namespace

TEST_CASE("VRI Validation enumerates the real device objects")
{
    for (const auto api : {VriGraphicsAPI_Vulkan, VriGraphicsAPI_D3D12})
    {
        VriDeviceCreationDesc dc  = vriDefaultDeviceCreationDesc();
        dc.coordinates.clipSpaceY = VriClipSpaceY_Up;
        dc.graphicsAPI            = api;
        dc.enableValidation       = VRI_TRUE;
        dc.bestEffort             = VRI_TRUE;
        VriDevice* dev            = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
        {
            MESSAGE("backend unavailable: " << static_cast<int>(api));
            continue;
        }
        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
        REQUIRE(c.EnumerateObjects != nullptr);
        VriBufferDesc desc {};
        desc.size           = 256;
        desc.usage          = VriBufferUsage_TransferSrc;
        desc.memoryLocation = VriMemoryLocation_HostUpload;
        VriBuffer* buffer   = nullptr;
        REQUIRE(c.CreateBuffer(dev, &desc, &buffer) == VriResult_Success);
        uint32_t count = 0;
        REQUIRE(c.EnumerateObjects(dev, &count, nullptr) == VriResult_Success);
        REQUIRE(count > 0);
        std::vector<VriObjectInfo> objects(count);
        REQUIRE(c.EnumerateObjects(dev, &count, objects.data()) == VriResult_Success);
        bool found = false;
        for (uint32_t i = 0; i < count; ++i)
            found |= objects[i].handle == buffer;
        CHECK(found);
        c.DestroyBuffer(buffer);
        vriDestroyDevice(dev);
    }
}

TEST_CASE("VRI Validation flags a draw issued outside a render pass")
{
    MsgState             state;
    VriCallbackInterface cb {};
    cb.userArg         = &state;
    cb.MessageCallback = OnMessage;

    VriDevice* dev = CreateAnyValidated(&cb);
    if (!dev)
    {
        MESSAGE("no backend available - skipped");
        return;
    }

    VriCoreInterface c {};
    REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);

    VriCommandAllocator* alloc = nullptr;
    REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
    VriCommandBuffer* cmd = nullptr;
    REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);

    REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
    const int   before = state.errors;
    VriDrawDesc draw {};
    draw.vertexNum   = 3;
    draw.instanceNum = 1;
    c.CmdDraw(cmd, &draw); // ERROR: no active render pass -> reported + suppressed
    CHECK(state.errors > before);
    REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);

    c.DestroyCommandAllocator(alloc);
    vriDestroyDevice(dev);
}

namespace
{
    struct PushWarnings
    {
        std::vector<std::string> messages;
    };
    void VRI_CALL OnPushWarning(void* userArg, VriMessageSeverity severity, const char* message)
    {
        if (severity == VriMessageSeverity_Warning && std::string(message).starts_with("CreatePipelineLayout"))
            static_cast<PushWarnings*>(userArg)->messages.emplace_back(message);
    }
} // namespace

// WebGPU immediate data holds at most 64 bytes. Validation warns about a larger push-constant block on every backend,
// WebGPU included, and the layout is still created; WebGPU refuses pipelines with it later.
TEST_CASE("VRI Validation warns about a push-constant block larger than WebGPU's 64 bytes")
{
    int ran = 0;
    for (const auto api : {VriGraphicsAPI_Vulkan,
                           VriGraphicsAPI_D3D12,
                           VriGraphicsAPI_OpenGL,
                           VriGraphicsAPI_Metal,
                           VriGraphicsAPI_WebGPU})
    {
        PushWarnings               warnings;
        const VriCallbackInterface cb {&warnings, OnPushWarning};
        VriDeviceCreationDesc      dc = vriDefaultDeviceCreationDesc();
        dc.graphicsAPI                = api;
        dc.enableValidation           = VRI_TRUE;
        dc.callbackInterface          = &cb;
        VriDevice* dev                = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
        {
            MESSAGE("backend unavailable: " << static_cast<int>(api));
            continue;
        }
        ++ran;
        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);

        for (const uint32_t size : {64u, 80u})
        {
            warnings.messages.clear();
            VriPushConstantDesc pcd {};
            pcd.size         = size;
            pcd.shaderStages = VriShaderStage_Vertex;
            VriPipelineLayoutDesc ld {};
            ld.pushConstants          = &pcd;
            ld.pushConstantNum        = 1;
            VriPipelineLayout* layout = nullptr;
            CHECK(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);
            if (size == 64u)
            {
                CHECK(warnings.messages.empty());
            }
            else
            {
                REQUIRE(warnings.messages.size() == 1);
                CHECK(warnings.messages[0] ==
                      "CreatePipelineLayout: the push-constant block is 80 bytes; WebGPU immediate data holds at most "
                      "64 bytes, so a pipeline with this layout fails on WebGPU");
            }
            c.DestroyPipelineLayout(layout);
        }
        vriDestroyDevice(dev);
    }
    CHECK(ran > 0);
}
