// WebGPU object lifetime: destroying a command allocator frees the command buffers created from it, with the
// repacked-upload buffers they still hold, so nothing the backend created keeps the WebGPU device alive after
// vriDestroyDevice. A WebGPU object holds its device, and on Direct3D 12 Dawn's device holds the adapter's
// ID3D12Device, which D3D12 hands out once per adapter and process; that device's reference count shows whether the
// WebGPU device went away.
//
// The count covers the whole process: a Direct3D 12 device, or a WebGPU device that an earlier test case leaked, also
// holds that ID3D12Device and fails this test, which then points here rather than at the leak. In the Windows test
// process built without the Direct3D 12 backend (test_main.cpp) no Direct3D 12 device is created.
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
    // The device of the adapter the WebGPU device runs on, matched by vendor and device ID: VriAdapterDesc carries no
    // LUID, so on a machine with two adapters of the same model this takes the first. D3D12CreateDevice returns the
    // existing device of that adapter if anything still holds one.
    ComPtr<ID3D12Device> AdapterDevice(uint32_t vendorId, uint32_t deviceId)
    {
        ComPtr<IDXGIFactory4> factory;
        REQUIRE(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))));
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
        {
            DXGI_ADAPTER_DESC1 desc = {};
            adapter->GetDesc1(&desc);
            ComPtr<ID3D12Device> device;
            if (desc.VendorId == vendorId && desc.DeviceId == deviceId &&
                SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
                return device;
            adapter.Reset();
        }
        return nullptr;
    }
} // namespace

TEST_CASE("WebGPU: destroying the device releases every command buffer and upload its allocators created")
{
    VriDeviceCreationDesc dc = vriDefaultDeviceCreationDesc();
    dc.graphicsAPI           = VriGraphicsAPI_WebGPU;
    VriDevice* dev           = nullptr;
    if (vriCreateDevice(&dc, &dev) != VriResult_Success)
    {
        MESSAGE("WebGPU unavailable - skipping");
        return;
    }
    VriCoreInterface c {};
    REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
    const VriDeviceDesc& desc = *c.GetDeviceDesc(dev);
    if (desc.nativeAPI != VriGraphicsAPI_D3D12)
    {
        MESSAGE("WebGPU does not run on Direct3D 12 here - skipping");
        vriDestroyDevice(dev);
        return;
    }
    const uint32_t vendorId = desc.adapter.vendorId;
    const uint32_t deviceId = desc.adapter.deviceId;
    VriQueue*      queue    = nullptr;
    REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &queue) == VriResult_Success);

    // 5 RGBA8 texels make a 20-byte row, which WebGPU copies only from a 256-byte pitch, so every upload repacks
    // the rows into a buffer the command buffer holds until it is begun again or freed.
    VriTextureDesc td {};
    td.type             = VriTextureType_2D;
    td.format           = VriFormat_RGBA8_UNORM;
    td.width            = 5;
    td.height           = 4;
    td.depth            = 1;
    td.mipNum           = 1;
    td.layerNum         = 1;
    td.sampleNum        = 1;
    td.usage            = VriTextureUsage_ShaderResource | VriTextureUsage_TransferDst;
    td.memoryLocation   = VriMemoryLocation_Device;
    VriTexture* texture = nullptr;
    REQUIRE(c.CreateTexture(dev, &td, &texture) == VriResult_Success);
    VriBufferDesc bd {};
    bd.size           = 5 * 4 * 4;
    bd.usage          = VriBufferUsage_TransferSrc;
    bd.memoryLocation = VriMemoryLocation_HostUpload;
    VriBuffer* upload = nullptr;
    REQUIRE(c.CreateBuffer(dev, &bd, &upload) == VriResult_Success);

    VriCommandAllocator* alloc = nullptr;
    REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
    VriFence* fence = nullptr;
    REQUIRE(c.CreateFence(dev, 0, &fence) == VriResult_Success);
    for (uint64_t value = 1; value <= 3; ++value)
    {
        VriCommandBuffer* cmd = nullptr;
        REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);
        REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
        VriBufferTextureCopyDesc region {};
        c.CmdUploadBufferToTexture(cmd, texture, upload, &region);
        REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);
        VriFenceSubmitDesc signal {};
        signal.fence = fence;
        signal.value = value;
        VriQueueSubmitDesc submit {};
        submit.commandBuffers   = &cmd;
        submit.commandBufferNum = 1;
        submit.signalFences     = &signal;
        submit.signalFenceNum   = 1;
        REQUIRE(c.QueueSubmit(queue, &submit) == VriResult_Success);
        c.Wait(fence, value);
    }
    c.DestroyFence(fence);
    c.DestroyCommandAllocator(alloc);
    c.DestroyBuffer(upload);
    c.DestroyTexture(texture);
    vriDestroyDevice(dev);

    const ComPtr<ID3D12Device> device = AdapterDevice(vendorId, deviceId);
    REQUIRE(device);
    device->AddRef();
    const ULONG others = device->Release() - 1; // references besides this test's own
    CHECK(others == 0);
}
