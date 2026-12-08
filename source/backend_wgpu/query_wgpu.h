// query_wgpu.h - WebGPU query pools, which WebGPU does not support (see query_wgpu.cpp).
#pragma once

#include <vri/vri.h>

namespace vri::wgpu
{
    // Returns the query function table. Registered by every WebGPU device; CreateQueryPool
    // returns Unsupported.
    const VriQueryInterface* GetQueryInterfaceWGPU();
} // namespace vri::wgpu
