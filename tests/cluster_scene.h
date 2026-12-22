#pragma once

#include <doctest/doctest.h>
#include <vri/vri.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace
{
    // Two triangles -> CLAS addresses -> cluster BLAS address in the TLAS instance.
    // Both dependencies stay on the GPU, including reuse of a single scratch region.
    struct ClusterScene
    {
        VriClusterAccelerationStructureInterface api {};
        std::vector<VriBuffer*>                  buffers;

        void Build(const VriCoreInterface& c,
                   VriDevice*              dev,
                   VriCommandBuffer*       cmd,
                   VriBuffer*              vertices,
                   VriStridedBufferRegion  instanceAddress,
                   bool                    opaque,
                   bool                    useTemplates = false)
        {
            const auto& p  = *api.GetClusterProperties(dev);
            const bool  dx = c.GetDeviceDesc(dev)->nativeAPI == VriGraphicsAPI_D3D12;
            REQUIRE(p.maxVerticesPerCluster >= 3);
            REQUIRE(p.maxTrianglesPerCluster >= 1);
            MESSAGE("CLAS limits: vertices=" << p.maxVerticesPerCluster << " triangles=" << p.maxTrianglesPerCluster
                                             << " native validation=" << int(c.GetDeviceDesc(dev)->nativeValidation));

            auto allocate =
                [&](uint64_t size, VriBufferUsageFlags usage, uint64_t alignment, const void* data = nullptr) {
                    VriBufferDesc bd {};
                    bd.size           = size + alignment - 1;
                    bd.usage          = usage | VriBufferUsage_ShaderDeviceAddress;
                    bd.memoryLocation = data ? VriMemoryLocation_HostUpload : VriMemoryLocation_Device;
                    VriBuffer* b      = nullptr;
                    REQUIRE(c.CreateBuffer(dev, &bd, &b) == VriResult_Success);
                    buffers.push_back(b);
                    const uint64_t offset = (alignment - c.GetBufferDeviceAddress(b) % alignment) % alignment;
                    if (data)
                    {
                        std::memcpy(c.MapBuffer(b, offset, size), data, size);
                        c.UnmapBuffer(b);
                    }
                    return VriStridedBufferRegion {b, offset, 0, size};
                };
            auto address = [&](VriStridedBufferRegion r) { return c.GetBufferDeviceAddress(r.buffer) + r.offset; };

            VriClusterBuildDesc tri {}, bottom {};
            tri.input.type = useTemplates ? VriClusterBuildType_InstantiateTriangle : VriClusterBuildType_Triangles;
            tri.input.maxObjectCount               = 2;
            tri.input.maxTrianglesPerCluster       = 1;
            tri.input.maxTotalTriangleCount        = 2;
            tri.input.maxVerticesPerCluster        = 3;
            tri.input.maxTotalVertexCount          = 6;
            bottom.input.type                      = VriClusterBuildType_BottomLevel;
            bottom.input.maxObjectCount            = 1;
            bottom.input.maxClustersPerBottomLevel = bottom.input.maxTotalClusterCount = 2;
            VriClusterBuildSizes ts {}, bs {};
            auto                 invalid  = tri.input;
            invalid.maxVerticesPerCluster = invalid.maxTotalVertexCount = p.maxVerticesPerCluster + 1;
            CHECK(api.GetClusterBuildSizes(dev, &invalid, &ts) == VriResult_InvalidArgument);
            REQUIRE(api.GetClusterBuildSizes(dev, &tri.input, &ts) == VriResult_Success);
            REQUIRE(api.GetClusterBuildSizes(dev, &bottom.input, &bs) == VriResult_Success);
            REQUIRE(ts.storageSize > 0);
            REQUIRE(bs.storageSize > 0);
            tri.storage        = allocate(ts.storageSize, VriBufferUsage_AccelerationStorage, p.clusterAlignment);
            bottom.storage     = allocate(bs.storageSize, VriBufferUsage_AccelerationStorage, p.bottomLevelAlignment);
            const auto scratch = ts.scratchSize > bs.scratchSize ? ts.scratchSize : bs.scratchSize;
            if (scratch)
                tri.scratch = bottom.scratch = allocate(scratch, VriBufferUsage_StorageBuffer, p.scratchAlignment);

            const uint8_t            indices[] = {0, 1, 2};
            VriTriangleClusterRecord cluster {};
            cluster.clusterId        = 17;
            cluster.countsAndFormats = vriClusterCountsAndFormats(1, 3, 1);
            cluster.geometry         = opaque ? (1u << 31) : 0;
            cluster.indexBuffer = address(allocate(sizeof(indices), VriBufferUsage_AccelerationBuildInput, 4, indices));
            cluster.vertexBuffer = c.GetBufferDeviceAddress(vertices);
            // A second cluster with a disjoint footprint verifies the batch and the reference array.
            const float              second[]  = {-0.75f, -0.75f, 0.f, -0.625f, -0.5f, 0.f, -0.875f, -0.5f, 0.f};
            VriTriangleClusterRecord records[] = {cluster, cluster};
            records[1].clusterId               = 23;
            records[1].vertexBuffer =
                address(allocate(sizeof(second), VriBufferUsage_AccelerationBuildInput, 4, second));
            const uint32_t count = 2;
            tri.count            = allocate(sizeof(count), VriBufferUsage_AccelerationBuildInput, 4, &count);
            if (useTemplates)
            {
                REQUIRE(p.templateAlignment != 0);
                REQUIRE(p.templateBoundsAlignment != 0);
                VriClusterBuildDesc templates {};
                templates.input       = tri.input;
                templates.input.type  = VriClusterBuildType_TriangleTemplate;
                templates.input.flags = VriAccelerationStructureBuild_PreferFastTrace;
                VriClusterBuildSizes sizes {};
                REQUIRE(api.GetClusterBuildSizes(dev, &templates.input, &sizes) == VriResult_Success);
                REQUIRE(sizes.storageSize > 0);
                templates.storage =
                    allocate(sizes.storageSize, VriBufferUsage_AccelerationStorage, p.templateAlignment);
                if (sizes.scratchSize)
                    templates.scratch = allocate(sizes.scratchSize, VriBufferUsage_StorageBuffer, p.scratchAlignment);

                // Build without positions. Deliver the two addresses directly into
                // the strided input of the next GPU command, without a readback.
                VriTriangleClusterTemplateRecord topology[2] {};
                VriTriangleClusterInstanceRecord poses[2] {};
                for (unsigned i = 0; i < 2; ++i)
                {
                    topology[i].triangle              = records[i];
                    topology[i].triangle.vertexBuffer = 0;
                    poses[i].vertexBuffer             = records[i].vertexBuffer;
                    poses[i].vertexBufferStride       = 3 * sizeof(float);
                }
                templates.records = allocate(sizeof(topology), VriBufferUsage_AccelerationBuildInput, 8, topology);
                auto poseUsage    = VriBufferUsage_AccelerationBuildInput | VriBufferUsage_StorageBuffer;
                if (dx)
                {
                    // Upload heaps cannot receive UAV writes on D3D12.
                    auto source = allocate(sizeof(poses), VriBufferUsage_TransferSrc, 8, poses);
                    tri.records = allocate(sizeof(poses), poseUsage | VriBufferUsage_TransferDst, 8);
                    VriBufferCopyDesc copy {};
                    copy.srcOffset = source.offset;
                    copy.dstOffset = tri.records.offset;
                    copy.size      = sizeof(poses);
                    c.CmdCopyBuffer(cmd, tri.records.buffer, source.buffer, &copy);
                }
                else
                    tri.records = allocate(sizeof(poses), poseUsage, 8, poses);
                templates.addresses  = tri.records;
                constexpr auto field = offsetof(VriTriangleClusterInstanceRecord, templateAddress);
                templates.addresses.offset += field;
                templates.addresses.size -= field;
                templates.addresses.stride = sizeof(poses[0]);
                auto truncated             = templates;
                --truncated.records.size;
                CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &truncated) == VriResult_InvalidArgument);
                REQUIRE(api.CmdBuildClusterAccelerationStructures(cmd, &templates) == VriResult_Success);
                truncated = tri;
                --truncated.records.size;
                truncated.addresses = templates.addresses;
                CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &truncated) == VriResult_InvalidArgument);
            }
            else
                tri.records = allocate(sizeof(records), VriBufferUsage_AccelerationBuildInput, 8, records);
            tri.addresses = allocate(16, VriBufferUsage_StorageBuffer | VriBufferUsage_AccelerationBuildInput, 8);
            tri.sizes     = allocate(8, VriBufferUsage_StorageBuffer, 4);
            const VriClusterBottomLevelRecord blas = {2, dx ? 0u : 8u, address(tri.addresses)};
            bottom.records   = allocate(sizeof(blas), VriBufferUsage_AccelerationBuildInput, 8, &blas);
            bottom.addresses = instanceAddress;

            // Valid addresses, sizes and alignment cannot substitute for AS build input usage.
            auto bad    = tri;
            bad.records = allocate(sizeof(records), VriBufferUsage_IndirectBuffer, 8, records);
            CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &bad) == VriResult_InvalidArgument);
            bad       = tri;
            bad.count = allocate(sizeof(count), VriBufferUsage_IndirectBuffer, 4, &count);
            CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &bad) == VriResult_InvalidArgument);
            bad                = tri;
            bad.records.stride = UINT64_MAX - 7;
            CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &bad) == VriResult_InvalidArgument);
            bad = tri;
            bad.storage.size--;
            CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &bad) == VriResult_InvalidArgument);
            bad                  = tri;
            bad.addresses.offset = UINT64_MAX;
            CHECK(api.CmdBuildClusterAccelerationStructures(cmd, &bad) == VriResult_InvalidArgument);
            REQUIRE(api.CmdBuildClusterAccelerationStructures(cmd, &tri) == VriResult_Success);
            REQUIRE(api.CmdBuildClusterAccelerationStructures(cmd, &bottom) == VriResult_Success);
        }
    };
} // namespace
