// A GL device keeps working after a WebGPU device is created and destroyed on the same thread. Before 0.3.11, desktop
// wgpu-native's OpenGL backend made contexts of its own current while it looked for adapters and left none current,
// so every later GL call failed with GL_INVALID_OPERATION.
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <string>
#include <vector>

namespace
{
    void VRI_CALL RecordError(void* userArg, VriMessageSeverity severity, const char* message)
    {
        if (severity == VriMessageSeverity_Error)
            static_cast<std::vector<std::string>*>(userArg)->emplace_back(message ? message : "");
    }

    VriResult CreateAndDestroyTexture(const VriCoreInterface& c, VriDevice* dev)
    {
        VriTextureDesc td {};
        td.type           = VriTextureType_2D;
        td.format         = VriFormat_RGBA8_UNORM;
        td.width          = 16;
        td.height         = 16;
        td.depth          = 1;
        td.mipNum         = 1;
        td.layerNum       = 1;
        td.sampleNum      = 1;
        td.usage          = VriTextureUsage_ShaderResource | VriTextureUsage_TransferDst;
        td.memoryLocation = VriMemoryLocation_Device;
        VriTexture*     t = nullptr;
        const VriResult r = c.CreateTexture(dev, &td, &t);
        if (t)
            c.DestroyTexture(t);
        return r;
    }
} // namespace

TEST_CASE("A GL device keeps working after a WebGPU device is created and destroyed")
{
    std::vector<std::string> errors;
    VriCallbackInterface     callbacks = {&errors, RecordError};
    VriDeviceCreationDesc    gd        = vriDefaultDeviceCreationDesc();
    gd.graphicsAPI                     = VriGraphicsAPI_OpenGL;
    gd.callbackInterface               = &callbacks;
    VriDevice* gl                      = nullptr;
    if (vriCreateDevice(&gd, &gl) != VriResult_Success)
    {
        MESSAGE("[OpenGL] unavailable - skipped");
        return;
    }
    VriCoreInterface c {};
    REQUIRE(vriGetInterface(gl, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
    REQUIRE(CreateAndDestroyTexture(c, gl) == VriResult_Success);

    VriDeviceCreationDesc wd = vriDefaultDeviceCreationDesc();
    wd.graphicsAPI           = VriGraphicsAPI_WebGPU;
    VriDevice* webgpu        = nullptr;
    if (vriCreateDevice(&wd, &webgpu) != VriResult_Success)
    {
        MESSAGE("[WebGPU] unavailable - skipped");
        vriDestroyDevice(gl);
        return;
    }
    errors.clear();
    CHECK(CreateAndDestroyTexture(c, gl) == VriResult_Success);
    vriDestroyDevice(webgpu);
    CHECK(CreateAndDestroyTexture(c, gl) == VriResult_Success);
    for (const std::string& error : errors)
        MESSAGE(error);
    CHECK(errors.empty());
    vriDestroyDevice(gl);
}
