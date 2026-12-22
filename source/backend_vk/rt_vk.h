// rt_vk.h - Vulkan ray tracing interface (KHR acceleration structure + RT pipeline).
#pragma once

#include <vri/vri.h>

namespace vri::vk
{
    // The AS operations are shared by ray query and ray tracing pipelines.
    const VriRayTracingInterface*                   GetRayTracingInterfaceVK();
    const VriClusterAccelerationStructureInterface* GetClusterAccelerationStructureInterfaceVK();
} // namespace vri::vk
