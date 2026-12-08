// Phase-0 smoke tests for the VRI entry points and C++ wrapper.
//
// On Windows the suite runs as two processes, one built without the WebGPU backend and one without Direct3D 12: a
// Direct3D 12 device with validation turns the debug layer on for the whole process, and Dawn then loses a WebGPU
// device on Direct3D 12 at the layer's first error (DETAIL.md, the desktop WebGPU notes).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <vri/vri.hpp>

TEST_CASE("vriEnumerateAdapters returns a count without crashing")
{
    VriAdapterDesc adapters[8];
    const uint32_t n = vriEnumerateAdapters(VriGraphicsAPI_Vulkan, adapters, 8);
    CHECK(n <= 8u);
}

TEST_CASE("vriCreateDevice rejects null arguments")
{
    CHECK(vriCreateDevice(nullptr, nullptr) == VriResult_InvalidArgument);
}

TEST_CASE("unsupported backend -> Unsupported, no leak via RAII")
{
    VriDeviceCreationDesc desc  = vriDefaultDeviceCreationDesc();
    desc.coordinates.clipSpaceY = VriClipSpaceY_Up;
    // D3D11 has no backend implementation anywhere (the option only sets a define;
    // there is no source/backend_d3d11 and no dispatch case), so it always reports
    // Unsupported regardless of platform or which backends are enabled. (Metal can no
    // longer serve as the "never compiled" probe now that the native backend exists.)
    desc.graphicsAPI = VriGraphicsAPI_D3D11;
    desc.bestEffort  = VRI_TRUE;

    auto device = vri::Device::create(desc);
    REQUIRE_FALSE(device.has_value());
    CHECK(device.error() == VriResult_Unsupported);
}
