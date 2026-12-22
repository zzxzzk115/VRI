// NVAPI implicit-destination cluster builds. Included in the core translation
// unit to share buffer state tracking with uploads, copies and barriers.
bool InitClusters(DeviceD3D12& device)
{
    if (NvAPI_Initialize() != NVAPI_OK)
        return false;
    NVAPI_D3D12_RAYTRACING_CLUSTER_OPERATIONS_CAPS caps {};
    if (NvAPI_D3D12_GetRaytracingCaps(
            device.Device(), NVAPI_D3D12_RAYTRACING_CAPS_TYPE_CLUSTER_OPERATIONS, &caps, sizeof(caps)) == NVAPI_OK &&
        (caps & NVAPI_D3D12_RAYTRACING_CLUSTER_OPERATIONS_CAP_STANDARD))
        return true;
    NvAPI_Unload();
    return false;
}

void ShutdownClusters() { NvAPI_Unload(); }

namespace
{
    using Inputs    = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_INPUTS;
    using Triangles = NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_TRIANGLE_CLUSTER_ARGS;
    using Topology  = NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_TRIANGLE_TEMPLATE_ARGS;
    using Pose      = NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_INSTANTIATE_TEMPLATE_ARGS;
    using Bottom    = NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_CLUSTER_ARGS;
    static_assert(sizeof(Triangles) == sizeof(VriTriangleClusterRecord));
    static_assert(offsetof(Triangles, indexBuffer) == offsetof(VriTriangleClusterRecord, indexBuffer));
    static_assert(offsetof(Triangles, vertexBuffer) == offsetof(VriTriangleClusterRecord, vertexBuffer));
    static_assert(sizeof(Topology) == sizeof(VriTriangleClusterTemplateRecord));
    static_assert(offsetof(Topology, instantiationBoundingBoxLimit) ==
                  offsetof(VriTriangleClusterTemplateRecord, boundingBoxLimit));
    static_assert(sizeof(Pose) == sizeof(VriTriangleClusterInstanceRecord));
    static_assert(offsetof(Pose, clusterTemplate) == offsetof(VriTriangleClusterInstanceRecord, templateAddress));
    static_assert(offsetof(Pose, vertexBuffer) == offsetof(VriTriangleClusterInstanceRecord, vertexBuffer));
    static_assert(sizeof(Bottom) == sizeof(VriClusterBottomLevelRecord));
    static_assert(offsetof(Bottom, clusterVAs) == offsetof(VriClusterBottomLevelRecord, clusterAddresses));

    constexpr VriClusterProperties kClusterLimits {256,
                                                   256,
                                                   NVAPI_D3D12_RAYTRACING_MAXIMUM_GEOMETRY_INDEX,
                                                   D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
                                                   NVAPI_D3D12_RAYTRACING_CLAS_BYTE_ALIGNMENT,
                                                   D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
                                                   NVAPI_D3D12_RAYTRACING_CLUSTER_TEMPLATE_BYTE_ALIGNMENT,
                                                   NVAPI_D3D12_RAYTRACING_CLUSTER_TEMPLATE_BOUNDS_BYTE_ALIGNMENT};

    const VriClusterProperties* VRI_CALL ClusterProperties(const VriDevice* device)
    {
        return device ? &kClusterLimits : nullptr;
    }

    struct ClusterBuild
    {
        Inputs   input {};
        uint32_t recordSize = 0;
        uint32_t alignment  = 0;

        VriResult Prepare(const DeviceD3D12& device, const VriClusterBuildInput& in, VriClusterBuildSizes& sizes)
        {
            if (!(device.EnabledFeatures() & VriFeature_ClusterAccelerationStructure))
                return VriResult_Unsupported;
            if (!in.maxObjectCount)
                return VriResult_InvalidArgument;
            input.maxArgCount = in.maxObjectCount;
            input.mode        = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_MODE_IMPLICIT_DESTINATIONS;
            if (in.flags == VriAccelerationStructureBuild_PreferFastTrace)
                input.flags = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_FLAG_FAST_TRACE;
            else if (in.flags == VriAccelerationStructureBuild_PreferFastBuild)
                input.flags = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_FLAG_FAST_BUILD;
            else if (in.flags)
                return VriResult_InvalidArgument;
            alignment = kClusterLimits.clusterAlignment;
            switch (in.type)
            {
                case VriClusterBuildType_BottomLevel:
                    if (!in.maxClustersPerBottomLevel || in.maxClustersPerBottomLevel > in.maxTotalClusterCount)
                        return VriResult_InvalidArgument;
                    input.type     = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_TYPE_BUILD_BLAS_FROM_CLAS;
                    input.clasDesc = {in.maxTotalClusterCount, in.maxClustersPerBottomLevel};
                    alignment      = kClusterLimits.bottomLevelAlignment;
                    recordSize     = sizeof(Bottom);
                    break;
                case VriClusterBuildType_Triangles:
                    input.type = NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_TYPE_BUILD_CLAS_FROM_TRIANGLES;
                    recordSize = sizeof(Triangles);
                    break;
                case VriClusterBuildType_TriangleTemplate:
                    input.type =
                        NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_TYPE_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES;
                    alignment  = kClusterLimits.templateAlignment;
                    recordSize = sizeof(Topology);
                    break;
                case VriClusterBuildType_InstantiateTriangle:
                    input.type =
                        NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_TYPE_INSTANTIATE_CLUSTER_TEMPLATES;
                    recordSize = sizeof(Pose);
                    break;
                default:
                    return VriResult_InvalidArgument;
            }
            if (in.type != VriClusterBuildType_BottomLevel)
            {
                if (!in.maxTrianglesPerCluster || !in.maxVerticesPerCluster ||
                    in.maxTrianglesPerCluster > kClusterLimits.maxTrianglesPerCluster ||
                    in.maxVerticesPerCluster > kClusterLimits.maxVerticesPerCluster ||
                    in.maxGeometryIndex > kClusterLimits.maxClusterGeometryIndex ||
                    in.maxTrianglesPerCluster > in.maxTotalTriangleCount ||
                    in.maxVerticesPerCluster > in.maxTotalVertexCount)
                    return VriResult_InvalidArgument;
                input.trianglesDesc = {DXGI_FORMAT_R32G32B32_FLOAT,
                                       in.maxGeometryIndex,
                                       1,
                                       in.maxTrianglesPerCluster,
                                       in.maxVerticesPerCluster,
                                       in.maxTotalTriangleCount,
                                       in.maxTotalVertexCount,
                                       0};
            }
            ComPtr<ID3D12Device5> dxr;
            if (FAILED(device.Device()->QueryInterface(IID_PPV_ARGS(&dxr))))
                return VriResult_Unsupported;
            NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_REQUIREMENTS_INFO      info {};
            NVAPI_GET_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_REQUIREMENTS_INFO_PARAMS args {
                NVAPI_GET_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_REQUIREMENTS_INFO_PARAMS_VER, &input, &info};
            if (NvAPI_D3D12_GetRaytracingMultiIndirectClusterOperationRequirementsInfo(dxr.Get(), &args) != NVAPI_OK)
                return VriResult_Failure;
            sizes = {info.resultDataMaxSizeInBytes, info.scratchDataSizeInBytes};
            return VriResult_Success;
        }
    };

    VriResult VRI_CALL ClusterSizes(const VriDevice*            device,
                                    const VriClusterBuildInput* input,
                                    VriClusterBuildSizes*       sizes)
    {
        if (!device || !input || !sizes)
            return VriResult_InvalidArgument;
        return ClusterBuild {}.Prepare(*Dev(device), *input, *sizes);
    }

    bool ClusterRange(DeviceD3D12&                  device,
                      const VriStridedBufferRegion& region,
                      VriBufferUsageFlags           usage,
                      uint32_t                      align,
                      uint64_t                      bytes,
                      uint32_t                      count,
                      D3D12_GPU_VIRTUAL_ADDRESS&    address)
    {
        auto*      b      = Buf(region.buffer);
        const auto stride = region.stride ? region.stride : bytes;
        if (!b || b->device != &device || !b->resource || (b->usage & usage) != usage ||
            (usage != VriBufferUsage_AccelerationStorage && (b->usage & VriBufferUsage_AccelerationStorage)) ||
            b->heapType == D3D12_HEAP_TYPE_READBACK ||
            ((usage & VriBufferUsage_StorageBuffer) && (!b->wantsUav || b->heapType != D3D12_HEAP_TYPE_DEFAULT)) ||
            region.offset > b->size || region.size > b->size - region.offset || region.size < bytes || !stride ||
            stride < bytes || (count > 1 && stride % align) || count - 1 > (region.size - bytes) / stride)
            return false;
        const auto base = GetBufferDeviceAddress(region.buffer);
        address         = base + region.offset;
        return base != 0 && address % align == 0;
    }

    VriResult VRI_CALL CmdClusters(VriCommandBuffer* cmd, const VriClusterBuildDesc* desc)
    {
        if (!cmd || !desc)
            return VriResult_InvalidArgument;
        auto*                cb     = CB(cmd);
        auto&                device = *cb->device;
        ClusterBuild         build;
        VriClusterBuildSizes sizes {};
        auto                 result = build.Prepare(device, desc->input, sizes);
        if (result != VriResult_Success)
            return result;
        NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_DESC op {};
        op.inputs            = build.input;
        const auto     n     = desc->input.maxObjectCount;
        constexpr auto read  = VriBufferUsage_AccelerationBuildInput;
        constexpr auto write = VriBufferUsage_StorageBuffer;
        // D3D12 tracks whole buffer states. Never transition an argument
        // resource to UAV while the same dispatch still needs to read it.
        const auto aliasesRead = [&](VriBuffer* b) {
            return b && (b == desc->records.buffer || b == desc->count.buffer);
        };
        if (aliasesRead(desc->addresses.buffer) || aliasesRead(desc->sizes.buffer) ||
            (sizes.scratchSize && aliasesRead(desc->scratch.buffer)) || desc->storage.stride ||
            (desc->records.stride && desc->records.stride != build.recordSize) ||
            !ClusterRange(device, desc->records, read, 8, build.recordSize, n, op.indirectArgArray.StartAddress) ||
            !ClusterRange(device,
                          desc->storage,
                          VriBufferUsage_AccelerationStorage,
                          build.alignment,
                          sizes.storageSize,
                          1,
                          op.batchResultData) ||
            !ClusterRange(device, desc->addresses, write, 8, 8, n, op.destinationAddressArray.StartAddress) ||
            (sizes.scratchSize && (desc->scratch.stride || !ClusterRange(device,
                                                                         desc->scratch,
                                                                         write,
                                                                         kClusterLimits.scratchAlignment,
                                                                         sizes.scratchSize,
                                                                         1,
                                                                         op.batchScratchData))) ||
            (desc->count.buffer &&
             (desc->count.stride || !ClusterRange(device, desc->count, read, 4, 4, 1, op.indirectArgCount))) ||
            (desc->sizes.buffer && !ClusterRange(device, desc->sizes, write, 4, 4, n, op.resultSizeArray.StartAddress)))
            return VriResult_InvalidArgument;
        op.indirectArgArray.StrideInBytes        = build.recordSize;
        op.destinationAddressArray.StrideInBytes = desc->addresses.stride ? desc->addresses.stride : 8;
        if (desc->sizes.buffer)
            op.resultSizeArray.StrideInBytes = desc->sizes.stride ? desc->sizes.stride : 4;
        ComPtr<ID3D12GraphicsCommandList4> list;
        if (FAILED(cb->list.As(&list)))
            return VriResult_Unsupported;
        constexpr auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        TransitionBuffer(cb, Buf(desc->records.buffer), srv);
        if (desc->count.buffer)
            TransitionBuffer(cb, Buf(desc->count.buffer), srv);
        if (sizes.scratchSize)
            TransitionBuffer(cb, Buf(desc->scratch.buffer), uav);
        if (desc->sizes.buffer)
            TransitionBuffer(cb, Buf(desc->sizes.buffer), uav);
        auto* addresses = Buf(desc->addresses.buffer);
        TransitionBuffer(cb, addresses, uav);
        NVAPI_RAYTRACING_EXECUTE_MULTI_INDIRECT_CLUSTER_OPERATION_PARAMS args {
            NVAPI_RAYTRACING_EXECUTE_MULTI_INDIRECT_CLUSTER_OPERATION_PARAMS_VER, &op};
        if (NvAPI_D3D12_RaytracingExecuteMultiIndirectClusterOperation(list.Get(), &args) != NVAPI_OK)
            return VriResult_Failure;
        // Order scratch reuse and implicit AS writes. The address table can be
        // the next build's argument buffer or the instance array of a DXR TLAS.
        UavBarrier(cb, nullptr);
        if (addresses->usage & read)
            TransitionBuffer(cb, addresses, srv);
        return VriResult_Success;
    }
} // namespace

const VriClusterAccelerationStructureInterface* GetClusterInterfaceD3D12()
{
    static const VriClusterAccelerationStructureInterface table = {ClusterProperties, ClusterSizes, CmdClusters};
    return &table;
}
