/*
 * Opt in with VriFeature_ClusterAccelerationStructure and RayQuery or RayTracing.
 * Query VRI_INTERFACE_CLUSTER_ACCELERATION_STRUCTURE after checking the grant.
 * Vulkan (VK_NV_cluster_acceleration_structure) or D3D12 (NVAPI), implicit destinations.
 *
 * Build triangle clusters (CLAS), then build a bottom level from their addresses.
 * Only the latter addresses go into conventional TLAS instance records. Keep both
 * storage buffers alive through traversal. These objects have no individual handles.
 */
#ifndef VRI_EXT_CLUSTER_ACCELERATION_STRUCTURE_H
#define VRI_EXT_CLUSTER_ACCELERATION_STRUCTURE_H

#include "vri_ext_raytracing.h"

VRI_EXTERN_C_BEGIN

typedef struct VriClusterProperties
{
    uint32_t maxVerticesPerCluster;
    uint32_t maxTrianglesPerCluster;
    uint32_t maxClusterGeometryIndex;
    uint32_t scratchAlignment;
    uint32_t clusterAlignment;
    uint32_t bottomLevelAlignment;
    uint32_t templateAlignment;
    uint32_t templateBoundsAlignment;
} VriClusterProperties;

typedef enum VriClusterBuildType
{
    VriClusterBuildType_Triangles = 0,
    VriClusterBuildType_BottomLevel,
    VriClusterBuildType_TriangleTemplate,
    VriClusterBuildType_InstantiateTriangle,
    VriClusterBuildType_MaxEnum = 0x7fffffff
} VriClusterBuildType;

/* Input bounds for both sizing and recording. Actual GPU records must fit all
   declared per-object and batch bounds. The triangle path uses float3 positions. */
typedef struct VriClusterBuildInput
{
    VriClusterBuildType type;
    uint32_t maxObjectCount;
    VriAccelerationStructureBuildFlags flags; /* 0, PreferFastTrace or PreferFastBuild */
    /* Triangles, TriangleTemplate and InstantiateTriangle */
    uint32_t maxTrianglesPerCluster;
    uint32_t maxVerticesPerCluster;
    uint32_t maxTotalTriangleCount;
    uint32_t maxTotalVertexCount;
    uint32_t maxGeometryIndex;
    /* BottomLevel */
    uint32_t maxClustersPerBottomLevel;
    uint32_t maxTotalClusterCount;
} VriClusterBuildInput;

typedef struct VriClusterBuildSizes
{
    uint64_t storageSize;
    uint64_t scratchSize;
} VriClusterBuildSizes;

/* GPU record. Zero initialize. Each cluster uses one geometry index. Vertex and
   index addresses refer to AccelerationBuildInput buffers. Indices are local to
   the cluster. The two strides are in bytes, zero for tightly packed data. */
typedef struct VriTriangleClusterRecord
{
    uint32_t clusterId; /* caller ID, 0xffffffff is reserved */
    uint32_t reservedFlags;
    uint32_t countsAndFormats; /* see vriClusterCountsAndFormats */
    uint32_t geometry; /* low 24 bits: geometry index, bit 31: opaque */
    uint16_t indexBufferStride;
    uint16_t vertexBufferStride;
    uint32_t reservedStrides;
    uint64_t indexBuffer;
    uint64_t vertexBuffer;
    uint64_t reservedAddresses[3];
} VriTriangleClusterRecord;

/* Build reusable topology. triangle.vertexBuffer may be zero. An optional
   templateBoundsAlignment-aligned address points to six floats (minXYZ, maxXYZ)
   enclosing every future instance of this template. Zero means unrestricted. */
typedef struct VriTriangleClusterTemplateRecord
{
    VriTriangleClusterRecord triangle;
    uint64_t boundingBoxLimit;
} VriTriangleClusterTemplateRecord;

/* Instantiate a CLAS with the template's topology and new float3 positions.
   Keep the template alive through instantiation. Offsets add to the template
   IDs. The high eight bits of geometryIndexOffset must be zero. */
typedef struct VriTriangleClusterInstanceRecord
{
    uint32_t clusterIdOffset;
    uint32_t geometryIndexOffset;
    uint64_t templateAddress;
    uint64_t vertexBuffer; /* always required on D3D12; Vulkan can reuse template positions */
    uint64_t vertexBufferStride; /* bytes */
} VriTriangleClusterInstanceRecord;

/* Byte widths 1, 2 and 4 denote unsigned 8-, 16- and 32-bit indices.
   The unused micromap index format must also be a single bit. */
static inline uint32_t vriClusterCountsAndFormats(uint32_t triangles, uint32_t vertices, uint32_t indexBytes)
{
    return triangles | (vertices << 9) | (indexBytes << 24) | (1u << 28);
}

/* GPU record. References must be unique within each bottom level. */
typedef struct VriClusterBottomLevelRecord
{
    uint32_t clusterCount;
    uint32_t addressStride; /* Vulkan: >= 8. D3D12: reserved, set 0 for packed 8-byte addresses. */
    uint64_t clusterAddresses; /* address of the array of CLAS addresses */
} VriClusterBottomLevelRecord;

/* All regions require ShaderDeviceAddress (implicit with AccelerationStorage or
   AccelerationBuildInput). size is the accessible byte range at offset. Zero
   stride selects tightly packed elements. Flat regions have zero stride.
   Alignment applies to device address + offset. Regions must not overlap.
   Zero initialize unused optional regions. D3D12 requires tightly packed input
   records, device-local writable regions and distinct input and output buffers. */
typedef struct VriClusterBuildDesc
{
    VriClusterBuildInput input;
    VriStridedBufferRegion records;   /* AccelerationBuildInput, GPU records selected by input.type */
    VriStridedBufferRegion count;     /* optional AccelerationBuildInput, uint32_t <= maxObjectCount */
    VriStridedBufferRegion storage;   /* AccelerationStorage, flat, sized by GetClusterBuildSizes */
    VriStridedBufferRegion scratch;   /* StorageBuffer, flat, sized by GetClusterBuildSizes */
    VriStridedBufferRegion addresses; /* StorageBuffer output, uint64_t per object */
    VriStridedBufferRegion sizes;     /* optional StorageBuffer output, uint32_t per object */
} VriClusterBuildDesc;

typedef struct VriClusterAccelerationStructureInterface
{
    const VriClusterProperties* (VRI_CALL* GetClusterProperties)(const VriDevice* device);
    VriResult (VRI_CALL* GetClusterBuildSizes)(const VriDevice* device, const VriClusterBuildInput* input,
                                             VriClusterBuildSizes* sizes);
    /* Records a batch and a dependency for the next AS build, including reuse
       of scratch. Synchronize earlier GPU producers of records/count as indirect
       reads at AccelerationStructureBuild. Cross-queue ordering is caller-owned. */
    VriResult (VRI_CALL* CmdBuildClusterAccelerationStructures)(VriCommandBuffer* cmd,
                                                              const VriClusterBuildDesc* desc);
} VriClusterAccelerationStructureInterface;

VRI_EXTERN_C_END

#endif /* VRI_EXT_CLUSTER_ACCELERATION_STRUCTURE_H */
