// VK_NV_cluster_acceleration_structure: batched CLAS and cluster BLAS builds.
#include "rt_vk.h"

#include "device_vk.h"

#include <cstddef>

namespace vri::vk
{
    namespace
    {
        using Triangles   = VkClusterAccelerationStructureBuildTriangleClusterInfoNV;
        using BottomLevel = VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV;
        using Template    = VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV;
        using Instance    = VkClusterAccelerationStructureInstantiateClusterInfoNV;
        static_assert(sizeof(VriTriangleClusterTemplateRecord) == sizeof(Template));
        static_assert(offsetof(VriTriangleClusterTemplateRecord, boundingBoxLimit) ==
                      offsetof(Template, instantiationBoundingBoxLimit));
        static_assert(offsetof(Template, vertexBuffer) == offsetof(Triangles, vertexBuffer));
        static_assert(sizeof(VriTriangleClusterInstanceRecord) == sizeof(Instance));
        static_assert(offsetof(VriTriangleClusterInstanceRecord, templateAddress) ==
                      offsetof(Instance, clusterTemplateAddress));
        static_assert(offsetof(VriTriangleClusterInstanceRecord, vertexBuffer) == offsetof(Instance, vertexBuffer));
        static_assert(offsetof(VriTriangleClusterInstanceRecord, vertexBufferStride) ==
                      offsetof(Instance, vertexBuffer) + offsetof(VkStridedDeviceAddressNV, strideInBytes));
        static_assert(sizeof(VriTriangleClusterRecord) == sizeof(Triangles));
        static_assert(offsetof(VriTriangleClusterRecord, geometry) ==
                      offsetof(Triangles, baseGeometryIndexAndGeometryFlags));
        static_assert(offsetof(VriTriangleClusterRecord, indexBufferStride) == offsetof(Triangles, indexBufferStride));
        static_assert(offsetof(VriTriangleClusterRecord, indexBuffer) == offsetof(Triangles, indexBuffer));
        static_assert(offsetof(VriTriangleClusterRecord, vertexBuffer) == offsetof(Triangles, vertexBuffer));
        static_assert(sizeof(VriClusterBottomLevelRecord) == sizeof(BottomLevel));
        static_assert(offsetof(VriClusterBottomLevelRecord, clusterAddresses) ==
                      offsetof(BottomLevel, clusterReferences));

        const VriClusterProperties* VRI_CALL GetProperties(const VriDevice* device)
        {
            return device ? &reinterpret_cast<const DeviceVK*>(device)->ClusterProperties() : nullptr;
        }

        // Both the size query and command must use the same limits and flags.
        // Own the pointed-to input here until the native call returns.
        struct Build
        {
            uint32_t                                  recordSize = 0;
            uint32_t                                  alignment  = 0;
            VkClusterAccelerationStructureInputInfoNV info       = {
                VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
            VkClusterAccelerationStructureTriangleClusterInputNV triangles = {
                VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
            VkClusterAccelerationStructureClustersBottomLevelInputNV bottom = {
                VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};

            bool Init(const VriClusterProperties& p, const VriClusterBuildInput& in)
            {
                if (!in.maxObjectCount)
                    return false;
                info.maxAccelerationStructureCount = in.maxObjectCount;
                info.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
                if (in.flags == VriAccelerationStructureBuild_PreferFastBuild)
                    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
                else if (in.flags == VriAccelerationStructureBuild_PreferFastTrace)
                    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                else if (in.flags)
                    return false;

                if (in.type == VriClusterBuildType_BottomLevel)
                {
                    recordSize = sizeof(BottomLevel);
                    alignment  = p.bottomLevelAlignment;
                    if (!in.maxClustersPerBottomLevel || in.maxClustersPerBottomLevel > in.maxTotalClusterCount)
                        return false;
                    info.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
                    info.opInput.pClustersBottomLevel              = &bottom;
                    bottom.maxTotalClusterCount                    = in.maxTotalClusterCount;
                    bottom.maxClusterCountPerAccelerationStructure = in.maxClustersPerBottomLevel;
                    return true;
                }

                alignment = p.clusterAlignment;
                switch (in.type)
                {
                    case VriClusterBuildType_Triangles:
                        info.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
                        recordSize  = sizeof(Triangles);
                        break;
                    case VriClusterBuildType_TriangleTemplate:
                        info.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV;
                        recordSize  = sizeof(Template);
                        alignment   = p.templateAlignment;
                        break;
                    case VriClusterBuildType_InstantiateTriangle:
                        info.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
                        recordSize  = sizeof(Instance);
                        break;
                    default:
                        return false;
                }
                if (!in.maxTrianglesPerCluster || !in.maxVerticesPerCluster ||
                    in.maxTrianglesPerCluster > p.maxTrianglesPerCluster ||
                    in.maxVerticesPerCluster > p.maxVerticesPerCluster ||
                    in.maxTrianglesPerCluster > in.maxTotalTriangleCount ||
                    in.maxVerticesPerCluster > in.maxTotalVertexCount ||
                    in.maxGeometryIndex >= p.maxClusterGeometryIndex)
                    return false;
                info.opInput.pTriangleClusters          = &triangles;
                triangles.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
                triangles.maxGeometryIndexValue         = in.maxGeometryIndex;
                triangles.maxClusterUniqueGeometryCount = 1;
                triangles.maxClusterTriangleCount       = in.maxTrianglesPerCluster;
                triangles.maxClusterVertexCount         = in.maxVerticesPerCluster;
                triangles.maxTotalTriangleCount         = in.maxTotalTriangleCount;
                triangles.maxTotalVertexCount           = in.maxTotalVertexCount;
                return true;
            }

            VriClusterBuildSizes Sizes(const DeviceVK& d) const
            {
                VkAccelerationStructureBuildSizesInfoKHR sizes = {
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                d.Vkd().vkGetClusterAccelerationStructureBuildSizesNV(d.Device(), &info, &sizes);
                return {sizes.accelerationStructureSize, sizes.buildScratchSize};
            }
        };

        VriResult VRI_CALL GetSizes(const VriDevice*            device,
                                    const VriClusterBuildInput* input,
                                    VriClusterBuildSizes*       sizes)
        {
            const auto* d = reinterpret_cast<const DeviceVK*>(device);
            Build       build;
            if (!d || !input || !sizes)
                return VriResult_InvalidArgument;
            if (!(d->EnabledFeatures() & VriFeature_ClusterAccelerationStructure))
                return VriResult_Unsupported;
            if (!build.Init(d->ClusterProperties(), *input))
                return VriResult_InvalidArgument;
            *sizes = build.Sizes(*d);
            return VriResult_Success;
        }

        // Check the entire reachable span without overflowing offset + stride * count.
        bool Region(const DeviceVK&                  d,
                    const VriStridedBufferRegion&    r,
                    VkBufferUsageFlags               usage,
                    uint64_t                         alignment,
                    uint64_t                         bytes,
                    uint32_t                         count,
                    VkStridedDeviceAddressRegionKHR& out)
        {
            const auto* b = reinterpret_cast<const BufferVK*>(r.buffer);
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            const uint64_t stride = r.stride ? r.stride : bytes;
            if (!alignment || !b || b->device != &d || (b->usage & usage) != usage || r.offset > b->size ||
                r.size > b->size - r.offset || r.size < bytes || !stride || stride < bytes ||
                (count > 1 && stride % alignment) || count - 1 > (r.size - bytes) / stride)
                return false;
            VkBufferDeviceAddressInfo address = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            address.buffer                    = b->buffer;
            const VkDeviceAddress base        = d.Vkd().vkGetBufferDeviceAddress(d.Device(), &address);
            out                               = {base + r.offset, stride, r.size};
            return base && out.deviceAddress % alignment == 0;
        }

        bool Flat(const DeviceVK&               d,
                  const VriStridedBufferRegion& r,
                  VkBufferUsageFlags            usage,
                  uint64_t                      alignment,
                  uint64_t                      bytes,
                  VkDeviceAddress&              address)
        {
            if (!bytes)
                return true;
            VkStridedDeviceAddressRegionKHR region {};
            if (r.stride || !Region(d, r, usage, alignment, bytes, 1, region))
                return false;
            address = region.deviceAddress;
            return true;
        }

        VriResult VRI_CALL CmdBuild(VriCommandBuffer* cmd, const VriClusterBuildDesc* desc)
        {
            if (!cmd || !desc)
                return VriResult_InvalidArgument;
            auto&       cb = *reinterpret_cast<CommandBufferVK*>(cmd);
            const auto& d  = *cb.device;
            if (!(d.EnabledFeatures() & VriFeature_ClusterAccelerationStructure))
                return VriResult_Unsupported;
            const auto& p  = d.ClusterProperties();
            const auto& in = desc->input;
            Build       build;
            if (!build.Init(p, in))
                return VriResult_InvalidArgument;

            VkClusterAccelerationStructureCommandsInfoNV op = {
                VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
            op.input         = build.info;
            const auto n     = in.maxObjectCount;
            const auto sizes = build.Sizes(d);
            // srcInfosArray and srcInfosCount use AS build input buffers (VUIDs 12305/12306).
            // Their synchronization access remains INDIRECT_COMMAND_READ.
            constexpr auto buildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
            constexpr auto storage    = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            if (!Region(d, desc->records, buildInput, 8, build.recordSize, n, op.srcInfosArray) ||
                (desc->count.buffer && !Flat(d, desc->count, buildInput, 4, 4, op.srcInfosCount)) ||
                !Flat(d,
                      desc->storage,
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                      build.alignment,
                      sizes.storageSize,
                      op.dstImplicitData) ||
                !Flat(d, desc->scratch, storage, p.scratchAlignment, sizes.scratchSize, op.scratchData) ||
                !Region(d, desc->addresses, storage, 8, 8, n, op.dstAddressesArray) ||
                (desc->sizes.buffer && !Region(d, desc->sizes, storage, 4, 4, n, op.dstSizesArray)))
                return VriResult_InvalidArgument;

            d.Vkd().vkCmdBuildClusterAccelerationStructureIndirectNV(cb.cmd, &op);
            // The next build can consume the address table as CLAS references or as
            // part of the TLAS instance array. Scratch may be reused across batches.
            VkMemoryBarrier2 barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            barrier.srcAccessMask                       = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            barrier.dstAccessMask                       = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT |
                                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
            VkDependencyInfo dep   = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &barrier;
            d.Ext().CmdPipelineBarrier2(cb.cmd, &dep);
            return VriResult_Success;
        }
    } // namespace

    const VriClusterAccelerationStructureInterface* GetClusterAccelerationStructureInterfaceVK()
    {
        static const VriClusterAccelerationStructureInterface table = {GetProperties, GetSizes, CmdBuild};
        return &table;
    }
} // namespace vri::vk
