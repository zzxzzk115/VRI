// VriDeviceDesc::hasAsyncComputeQueue says whether VriQueueType_Compute is a native queue other than the graphics
// queue. D3D12 and Metal always give compute its own queue, and GL and WebGPU never do. On Vulkan it depends on the
// graphics queue family's queue count, so the field is checked against the native VkQueues behind the two VRI queues.
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <string>

namespace
{
    void Check(VriGraphicsAPI api, const char* name, VriBool expected)
    {
        VriDeviceCreationDesc dc = vriDefaultDeviceCreationDesc();
        dc.graphicsAPI           = api;
        dc.bestEffort            = VRI_TRUE;
        VriDevice* dev           = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
        {
            MESSAGE("[" << std::string(name) << "] unavailable - skipped");
            return;
        }
        INFO(std::string(name));
        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
        const VriBool hasAsync = c.GetDeviceDesc(dev)->hasAsyncComputeQueue;
        MESSAGE("[" << std::string(name) << "] hasAsyncComputeQueue = " << std::string(hasAsync ? "true" : "false"));
        if (api == VriGraphicsAPI_Vulkan)
        {
            VriInteropInterface interop {};
            REQUIRE(vriGetInterface(dev, VRI_INTERFACE_INTEROP, sizeof(interop), &interop) == VriResult_Success);
            VriQueue* graphics = nullptr;
            VriQueue* compute  = nullptr;
            REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &graphics) == VriResult_Success);
            REQUIRE(c.GetQueue(dev, VriQueueType_Compute, 0, &compute) == VriResult_Success);
            const bool distinct = interop.GetQueueNativeHandle(graphics) != interop.GetQueueNativeHandle(compute);
            CHECK((hasAsync != VRI_FALSE) == distinct);
        }
        else
        {
            CHECK(hasAsync == expected);
        }
        vriDestroyDevice(dev);
    }
} // namespace

TEST_CASE("hasAsyncComputeQueue: compute has a native queue of its own exactly where the field says so")
{
    Check(VriGraphicsAPI_Vulkan, "Vulkan", VRI_FALSE); // checked against the native queues instead
    Check(VriGraphicsAPI_D3D12, "D3D12", VRI_TRUE);
    Check(VriGraphicsAPI_OpenGL, "OpenGL", VRI_FALSE);
    Check(VriGraphicsAPI_WebGPU, "WebGPU", VRI_FALSE);
    Check(VriGraphicsAPI_Metal, "Metal", VRI_TRUE);
}
