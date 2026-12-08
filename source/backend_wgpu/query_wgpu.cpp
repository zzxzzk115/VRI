// query_wgpu.cpp - VriQueryInterface for WebGPU, which supports no query pool:
// - timestamps: VRI's CmdWriteTimestamp records at any point of an encoder, which WebGPU allows only inside passes
//   (Dawn writes encoder timestamps only with its allow_unsafe_apis toggle, which VRI does not turn on);
// - occlusion: WebGPU binds the query set when a render pass begins, which VRI's pool-at-query-time API does not
//   express.
// Registered by every WebGPU device, so a caller learns this from CreateQueryPool. No pool exists, so the
// recording entry points are never reached.

#include "query_wgpu.h"

namespace vri::wgpu
{
    namespace
    {
        VriResult VRI_CALL CreateQueryPool(VriDevice*, const VriQueryPoolDesc* desc, VriQueryPool** out)
        {
            if (!desc || !out || desc->queryCount == 0)
                return VriResult_InvalidArgument;
            return VriResult_Unsupported;
        }

        void VRI_CALL     DestroyQueryPool(VriQueryPool*) {}
        uint32_t VRI_CALL GetQuerySize(const VriQueryPool*) { return sizeof(uint64_t); }
        void VRI_CALL     CmdResetQueries(VriCommandBuffer*, VriQueryPool*, uint32_t, uint32_t) {}
        void VRI_CALL     CmdWriteTimestamp(VriCommandBuffer*, VriQueryPool*, uint32_t) {}
        void VRI_CALL     CmdBeginQuery(VriCommandBuffer*, VriQueryPool*, uint32_t) {}
        void VRI_CALL     CmdEndQuery(VriCommandBuffer*, VriQueryPool*, uint32_t) {}
        void VRI_CALL     CmdCopyQueries(VriCommandBuffer*, VriQueryPool*, uint32_t, uint32_t, VriBuffer*, uint64_t) {}

        // WebGPU exposes no calibrated GPU+CPU timestamp pairing.
        VriResult VRI_CALL GetCalibratedTimestamps(VriDevice*, VriCalibratedTimestamps*)
        {
            return VriResult_Unsupported;
        }

        const VriQueryInterface g_queryWGPU = {
            CreateQueryPool,
            DestroyQueryPool,
            GetQuerySize,
            CmdResetQueries,
            CmdWriteTimestamp,
            CmdBeginQuery,
            CmdEndQuery,
            CmdCopyQueries,
            GetCalibratedTimestamps,
        };
    } // namespace

    const VriQueryInterface* GetQueryInterfaceWGPU() { return &g_queryWGPU; }
} // namespace vri::wgpu
