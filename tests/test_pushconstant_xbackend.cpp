// Cross-backend push-constant MATRIX parity. A triangle is transformed by a column-major
// float4x4 (Slang's / glm's default) carried in a PUSH CONSTANT, drawn into a 64x64
// offscreen target and read back. Vulkan / D3D12 / Metal upload the push blob as raw
// bytes and get it right; OpenGL has no push constants and emulates them by handing each
// matrix member to glUniformMatrix - which needs the correct transpose flag. Because
// SPIRV-Cross emits the same `v * M` GLSL for a matrix regardless of storage, a column-
// major matrix loaded with GL_FALSE is transposed (its translation column lands in the
// wrong slot and is silently dropped), so the transform is wrong on GL only. This is the
// regression guard for that bug (a plain float4x4 mvp in the model-viewer shader rendered
// nothing sensible on OpenGL until VRI's GL backend transposed column-major matrices).
//
// The identity case alone can't catch it (identity is pass-through), so two cases run:
//   - identity mvp        -> the triangle covers the center pixel (green).
//   - a large +x translation -> the triangle is pushed fully off-screen (center clears).
// A transposed matrix keeps identity looking fine but loses the translation, failing the
// second case on the affected backend only.
//
// WebGPU passes push constants as immediate data, which holds no matrices or arrays. The same transform is
// therefore also pushed as four float4 columns (triangle_push_columns.slang), the form every backend runs; the
// float4x4 form runs everywhere but WebGPU, which must refuse it with a reason.
#include <doctest/doctest.h>

#include <vri/vri.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "shaders/examples/shadow_depth_wgsl.h"       // g_shadowDepthWgsl: matrices in a uniform, rows pushed
#include "shaders/tests/push_nested_array_wgsl.h"     // g_pushNestedArrayWgsl (WebGPU must refuse it)
#include "shaders/tests/triangle_push_columns_spv.h"  // g_trianglePushColumnsSpv (Vulkan, OpenGL, Metal)
#include "shaders/tests/triangle_push_columns_wgsl.h" // g_trianglePushColumnsWgsl (WebGPU)
#include "shaders/tests/triangle_push_spv.h"          // g_trianglePushSpv  (Vulkan + OpenGL via SPIRV-Cross)
#include "shaders/tests/triangle_push_wgsl.h"         // g_trianglePushWgsl (WebGPU must refuse it)
#if defined(_WIN32)
#include "shaders/tests/triangle_push_columns_dxbc.h" // g_trianglePushColumnsDxbcVS / PS (D3D12)
#include "shaders/tests/triangle_push_dxbc.h"         // g_trianglePushDxbcVS + g_trianglePushDxbcPS (D3D12)
#endif

namespace
{
    constexpr uint32_t kW = 64;
    constexpr uint32_t kH = 64;

    // Column-major float4x4 (the shader declares `column_major`, matching vshadersystem /
    // the model-viewer). The translation lives in column 3, i.e. flat index 12 (tx) / 13 (ty).
    struct Mat4
    {
        float m[16];
    };
    Mat4 Identity() { return Mat4 {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}; }
    Mat4 TranslateX(float tx)
    {
        Mat4 r  = Identity();
        r.m[12] = tx; // column 3, row 0
        return r;
    }

    // Draw the SV_VertexID triangle transformed by `mvp` and report whether the center
    // pixel is green. vs/ps may alias the same multi-entry blob (SPIR-V / WGSL) or be
    // separate per-stage blobs (DXBC).
    bool RunPush(VriGraphicsAPI api,
                 const void*    vs,
                 size_t         vsSize,
                 const void*    ps,
                 size_t         psSize,
                 const Mat4&    mvp,
                 bool&          ran,
                 bool           partial      = false,
                 bool           beforePasses = false)
    {
        ran                       = false;
        VriDeviceCreationDesc dc  = vriDefaultDeviceCreationDesc();
        dc.coordinates.clipSpaceY = VriClipSpaceY_Up;
        dc.graphicsAPI            = api;
        dc.enableValidation       = VRI_TRUE;
        dc.bestEffort             = VRI_TRUE;
        VriDevice* dev            = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
            return false;
        ran = true;

        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
        VriQueue* queue = nullptr;
        REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &queue) == VriResult_Success);

        VriTextureDesc td {};
        td.type                    = VriTextureType_2D;
        td.format                  = VriFormat_RGBA8_UNORM;
        td.width                   = kW;
        td.height                  = kH;
        td.depth                   = 1;
        td.mipNum                  = 1;
        td.layerNum                = 1;
        td.sampleNum               = 1;
        td.usage                   = VriTextureUsage_ColorAttachment | VriTextureUsage_TransferSrc;
        td.memoryLocation          = VriMemoryLocation_Device;
        td.clearValue.color.f32[3] = 1.0f; // match the render-pass clear (opaque black)
        VriTexture* color          = nullptr;
        REQUIRE(c.CreateTexture(dev, &td, &color) == VriResult_Success);
        VriTextureViewDesc cvd {};
        cvd.texture              = color;
        cvd.viewType             = VriTextureViewType_2D;
        cvd.format               = VriFormat_Unknown;
        cvd.aspect               = VriImageAspect_Color;
        VriDescriptor* colorView = nullptr;
        REQUIRE(c.CreateTextureView(dev, &cvd, &colorView) == VriResult_Success);

        VriBufferDesc rbd {};
        rbd.size            = static_cast<uint64_t>(kW) * kH * 4;
        rbd.usage           = VriBufferUsage_TransferDst;
        rbd.memoryLocation  = VriMemoryLocation_HostReadback;
        VriBuffer* readback = nullptr;
        REQUIRE(c.CreateBuffer(dev, &rbd, &readback) == VriResult_Success);

        // Pipeline layout with a single 64-byte push constant (the float4x4), visible to
        // the vertex stage.
        VriPushConstantDesc pcd {};
        pcd.baseRegister = 0;
        pcd.size         = 64;
        pcd.shaderStages = VriShaderStage_Vertex;
        VriPipelineLayoutDesc ld {};
        ld.pushConstants          = &pcd;
        ld.pushConstantNum        = 1;
        ld.shaderStages           = VriShaderStage_Vertex | VriShaderStage_Fragment;
        VriPipelineLayout* layout = nullptr;
        REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);

        VriShaderDesc sh[2] {};
        sh[0].stage          = VriShaderStage_Vertex;
        sh[0].bytecode       = vs;
        sh[0].bytecodeSize   = vsSize;
        sh[0].entryPointName = "vertexMain";
        sh[1].stage          = VriShaderStage_Fragment;
        sh[1].bytecode       = ps;
        sh[1].bytecodeSize   = psSize;
        sh[1].entryPointName = "fragmentMain";

        VriColorAttachmentDesc ca {};
        ca.format         = VriFormat_RGBA8_UNORM;
        ca.colorWriteMask = VriColorWrite_RGBA;
        VriGraphicsPipelineDesc pd {};
        pd.pipelineLayout          = layout;
        pd.shaders                 = sh;
        pd.shaderNum               = 2;
        pd.inputAssembly.topology  = VriPrimitiveTopology_TriangleList;
        pd.rasterization.cullMode  = VriCullMode_None;
        pd.rasterization.lineWidth = 1.0f;
        pd.multisample.sampleNum   = 1;
        pd.outputMerger.colors     = &ca;
        pd.outputMerger.colorNum   = 1;
        VriPipeline* pipeline      = nullptr;
        REQUIRE(c.CreateGraphicsPipeline(dev, &pd, &pipeline) == VriResult_Success);

        VriCommandAllocator* alloc = nullptr;
        REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
        VriCommandBuffer* cmd = nullptr;
        REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);
        VriFence* fence = nullptr;
        REQUIRE(c.CreateFence(dev, 0, &fence) == VriResult_Success);

        REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
        {
            VriTextureBarrierDesc tb {};
            tb.texture       = color;
            tb.before.layout = VriLayout_Undefined;
            tb.before.stages = VriPipelineStage_None;
            tb.after.access  = VriAccess_ColorAttachmentWrite;
            tb.after.layout  = VriLayout_ColorAttachment;
            tb.after.stages  = VriPipelineStage_ColorAttachmentOutput;
            tb.aspect        = VriImageAspect_Color;
            VriBarrierGroupDesc g {};
            g.textures   = &tb;
            g.textureNum = 1;
            c.CmdBarrier(cmd, &g);
        }

        VriAttachmentDesc rt {};
        rt.view                    = colorView;
        rt.loadOp                  = VriAttachmentLoadOp_Clear;
        rt.storeOp                 = VriAttachmentStoreOp_Store;
        rt.clearValue.color.f32[3] = 1.0f;
        VriAttachmentsDesc att {};
        att.colors            = &rt;
        att.colorNum          = 1;
        att.renderArea.width  = kW;
        att.renderArea.height = kH;
        att.layerNum          = 1;
        if (beforePasses)
        {
            // The constants are set before any pass, a first pass only clears, and the draw is in a second pass: the
            // constants must outlive pass boundaries (WebGPU clears immediate data whenever a pass begins). The
            // pipeline is bound first because OpenGL sets constants on the bound pipeline's program.
            c.CmdSetPipeline(cmd, pipeline);
            c.CmdSetPipelineLayout(cmd, layout);
            c.CmdSetConstants(cmd, 0, mvp.m, sizeof(mvp.m));
            c.CmdBeginRendering(cmd, &att);
            c.CmdEndRendering(cmd);
            VriTextureBarrierDesc tb {};
            tb.texture       = color;
            tb.before.access = VriAccess_ColorAttachmentWrite;
            tb.before.layout = VriLayout_ColorAttachment;
            tb.before.stages = VriPipelineStage_ColorAttachmentOutput;
            tb.after         = tb.before;
            tb.aspect        = VriImageAspect_Color;
            VriBarrierGroupDesc g {};
            g.textures   = &tb;
            g.textureNum = 1;
            c.CmdBarrier(cmd, &g);
            rt.loadOp = VriAttachmentLoadOp_Load;
        }
        c.CmdBeginRendering(cmd, &att);
        VriViewport vp {0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
        c.CmdSetViewports(cmd, &vp, 1);
        VriRect sc {0, 0, kW, kH};
        c.CmdSetScissors(cmd, &sc, 1);
        c.CmdSetPipeline(cmd, pipeline);
        if (!beforePasses)
        {
            c.CmdSetPipelineLayout(cmd, layout); // Vulkan/D3D12 push constants target the bound layout
            c.CmdSetConstants(cmd, 0, mvp.m, sizeof(mvp.m));
        }
        if (partial)
        {
            // Updating the first column must retain the translation in the last column,
            // and still bind a complete matrix-sized Metal constant buffer.
            c.CmdSetConstants(cmd, 0, mvp.m, sizeof(float) * 4);
        }
        VriDrawDesc draw {};
        draw.vertexNum   = 3;
        draw.instanceNum = 1;
        c.CmdDraw(cmd, &draw);
        c.CmdEndRendering(cmd);

        {
            VriTextureBarrierDesc tb {};
            tb.texture       = color;
            tb.before.access = VriAccess_ColorAttachmentWrite;
            tb.before.layout = VriLayout_ColorAttachment;
            tb.before.stages = VriPipelineStage_ColorAttachmentOutput;
            tb.after.access  = VriAccess_CopySourceRead;
            tb.after.layout  = VriLayout_CopySource;
            tb.after.stages  = VriPipelineStage_Transfer;
            tb.aspect        = VriImageAspect_Color;
            VriBarrierGroupDesc g {};
            g.textures   = &tb;
            g.textureNum = 1;
            c.CmdBarrier(cmd, &g);
        }
        VriBufferTextureCopyDesc tc {};
        tc.texture.aspect   = VriImageAspect_Color;
        tc.texture.layerNum = 1;
        c.CmdReadbackTextureToBuffer(cmd, readback, color, &tc);
        REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);

        VriFenceSubmitDesc signal {};
        signal.fence = fence;
        signal.value = 1;
        VriQueueSubmitDesc submit {};
        submit.commandBuffers   = &cmd;
        submit.commandBufferNum = 1;
        submit.signalFences     = &signal;
        submit.signalFenceNum   = 1;
        c.QueueSubmit(queue, &submit);
        c.Wait(fence, 1);

        const uint8_t* px = static_cast<const uint8_t*>(c.MapBuffer(readback, 0, rbd.size));
        REQUIRE(px != nullptr);
        const uint32_t o     = ((kH / 2) * kW + (kW / 2)) * 4;
        const bool     green = (px[o + 1] == 255 && px[o + 0] < 128 && px[o + 2] < 128);
        c.UnmapBuffer(readback);

        c.DeviceWaitIdle(dev);
        c.DestroyFence(fence);
        c.DestroyCommandAllocator(alloc);
        c.DestroyPipeline(pipeline);
        c.DestroyPipelineLayout(layout);
        c.DestroyBuffer(readback);
        c.DestroyDescriptor(colorView);
        c.DestroyTexture(color);
        vriDestroyDevice(dev);
        return green;
    }

    // Assert the matrix push constant reaches the shader on `api`: identity draws the
    // triangle over the center (green), a large +x translation pushes it off (clear).
    void CheckBackend(const char*    name,
                      VriGraphicsAPI api,
                      const void*    vs,
                      size_t         vsN,
                      const void*    ps,
                      size_t         psN,
                      bool           partial      = false,
                      bool           beforePasses = false)
    {
        bool       ran     = false;
        const bool covered = RunPush(api, vs, vsN, ps, psN, Identity(), ran, partial, beforePasses);
        if (!ran)
        {
            std::fprintf(stderr, "[pushtest] %s: unavailable (skipped)\n", name);
            return;
        }
        bool       ran2       = false;
        const bool coveredOff = RunPush(api, vs, vsN, ps, psN, TranslateX(2.0f), ran2, partial, beforePasses);
        std::fprintf(stderr,
                     "[pushtest] %s: identity covered=%d (want 1), translated coveredOff=%d (want 0)\n",
                     name,
                     covered ? 1 : 0,
                     coveredOff ? 1 : 0);
        // identity mvp -> the triangle must cover the center (proves the matrix reached the shader)
        CHECK(covered);
        // +x translation -> the triangle is pushed fully off-screen (proves the value flows through)
        CHECK_FALSE(coveredOff);
    }
} // namespace

TEST_CASE("push-constant parity: a transform pushed as four float4 columns reaches the shader on each backend")
{
    CheckBackend("Metal columns",
                 VriGraphicsAPI_Metal,
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv),
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv));
    CheckBackend("Vulkan columns",
                 VriGraphicsAPI_Vulkan,
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv),
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv));
    CheckBackend("OpenGL columns",
                 VriGraphicsAPI_OpenGL,
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv),
                 g_trianglePushColumnsSpv,
                 sizeof(g_trianglePushColumnsSpv));
    CheckBackend("WebGPU columns",
                 VriGraphicsAPI_WebGPU,
                 g_trianglePushColumnsWgsl,
                 sizeof(g_trianglePushColumnsWgsl),
                 g_trianglePushColumnsWgsl,
                 sizeof(g_trianglePushColumnsWgsl));
#if defined(_WIN32)
    CheckBackend("D3D12 columns",
                 VriGraphicsAPI_D3D12,
                 g_trianglePushColumnsDxbcVS,
                 sizeof(g_trianglePushColumnsDxbcVS),
                 g_trianglePushColumnsDxbcPS,
                 sizeof(g_trianglePushColumnsDxbcPS));
#endif
}

// WebGPU immediate data holds no matrices, so this case leaves WebGPU out; the case below checks that WebGPU refuses
// the shader.
TEST_CASE("push-constant matrix parity: a float4x4 transform reaches the shader on each backend but WebGPU")
{
    CheckBackend("Metal",
                 VriGraphicsAPI_Metal,
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv),
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv));
    CheckBackend("Vulkan",
                 VriGraphicsAPI_Vulkan,
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv),
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv));
    CheckBackend("OpenGL",
                 VriGraphicsAPI_OpenGL,
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv),
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv));
#if defined(_WIN32)
    CheckBackend("D3D12",
                 VriGraphicsAPI_D3D12,
                 g_trianglePushDxbcVS,
                 sizeof(g_trianglePushDxbcVS),
                 g_trianglePushDxbcPS,
                 sizeof(g_trianglePushDxbcPS));
#endif
}

TEST_CASE("Metal partial push constants preserve untouched matrix columns")
{
    CheckBackend("Metal partial",
                 VriGraphicsAPI_Metal,
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv),
                 g_trianglePushSpv,
                 sizeof(g_trianglePushSpv),
                 true);
}

// Constants set before any pass must reach a draw in a later pass. WebGPU clears immediate data whenever a pass begins,
// so its backend sets the block again at the start of each pass.
TEST_CASE("push constants set before the passes reach a draw in a later pass on each backend")
{
    const struct
    {
        const char*    name;
        VriGraphicsAPI api;
        const void*    vs;
        size_t         vsSize;
        const void*    ps;
        size_t         psSize;
    } backends[] = {
        {"Metal before passes",
         VriGraphicsAPI_Metal,
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv),
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv)},
        {"Vulkan before passes",
         VriGraphicsAPI_Vulkan,
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv),
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv)},
        {"OpenGL before passes",
         VriGraphicsAPI_OpenGL,
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv),
         g_trianglePushColumnsSpv,
         sizeof(g_trianglePushColumnsSpv)},
        {"WebGPU before passes",
         VriGraphicsAPI_WebGPU,
         g_trianglePushColumnsWgsl,
         sizeof(g_trianglePushColumnsWgsl),
         g_trianglePushColumnsWgsl,
         sizeof(g_trianglePushColumnsWgsl)},
#if defined(_WIN32)
        {"D3D12 before passes",
         VriGraphicsAPI_D3D12,
         g_trianglePushColumnsDxbcVS,
         sizeof(g_trianglePushColumnsDxbcVS),
         g_trianglePushColumnsDxbcPS,
         sizeof(g_trianglePushColumnsDxbcPS)},
#endif
    };
    for (const auto& b : backends)
        CheckBackend(b.name, b.api, b.vs, b.vsSize, b.ps, b.psSize, false, true);
}

namespace
{
    struct Messages
    {
        std::vector<std::string> errors;
    };

    void VRI_CALL CollectErrors(void* userArg, VriMessageSeverity severity, const char* message)
    {
        if (severity == VriMessageSeverity_Error)
            static_cast<Messages*>(userArg)->errors.emplace_back(message);
    }

    // Creates a WebGPU pipeline whose layout pushes `pushSize` bytes and destroys it again; returns what
    // CreateGraphicsPipeline returned. `wgsl` holds vertexMain and fragmentMain. With `sceneLayout`, the layout and
    // pipeline are the ones of shadow_depth.slang: a constant buffer in set 0, two float3 attributes, depth only.
    VriResult CreatePushPipeline(const VriCoreInterface& c,
                                 VriDevice*              dev,
                                 uint32_t                pushSize,
                                 const char*             wgsl,
                                 size_t                  wgslSize,
                                 bool                    sceneLayout = false)
    {
        VriPushConstantDesc pcd {};
        pcd.size         = pushSize;
        pcd.shaderStages = VriShaderStage_Vertex | VriShaderStage_Fragment;
        VriDescriptorRangeDesc range {};
        range.descriptorNum  = 1;
        range.descriptorType = VriDescriptorType_ConstantBuffer;
        range.shaderStages   = VriShaderStage_Vertex;
        VriDescriptorSetDesc set {};
        set.ranges   = &range;
        set.rangeNum = 1;
        VriPipelineLayoutDesc ld {};
        ld.pushConstants          = &pcd;
        ld.pushConstantNum        = 1;
        ld.descriptorSets         = sceneLayout ? &set : nullptr;
        ld.descriptorSetNum       = sceneLayout ? 1u : 0u;
        VriPipelineLayout* layout = nullptr;
        REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);

        VriShaderDesc sh[2] {};
        sh[0].stage          = VriShaderStage_Vertex;
        sh[0].bytecode       = wgsl;
        sh[0].bytecodeSize   = wgslSize;
        sh[0].entryPointName = "vertexMain";
        sh[1].stage          = VriShaderStage_Fragment;
        sh[1].bytecode       = wgsl;
        sh[1].bytecodeSize   = wgslSize;
        sh[1].entryPointName = "fragmentMain";

        VriVertexAttributeDesc attrs[2] {};
        attrs[0].format = VriFormat_RGB32_SFLOAT;
        attrs[1].format = VriFormat_RGB32_SFLOAT;
        attrs[1].offset = 12;
        VriVertexStreamDesc stream {};
        stream.stride   = 24;
        stream.stepRate = VriVertexStepRate_PerVertex;
        VriColorAttachmentDesc ca {};
        ca.format         = VriFormat_RGBA8_UNORM;
        ca.colorWriteMask = VriColorWrite_RGBA;

        VriGraphicsPipelineDesc pd {};
        pd.pipelineLayout          = layout;
        pd.shaders                 = sh;
        pd.shaderNum               = 2;
        pd.inputAssembly.topology  = VriPrimitiveTopology_TriangleList;
        pd.rasterization.cullMode  = VriCullMode_None;
        pd.rasterization.lineWidth = 1.0f;
        pd.multisample.sampleNum   = 1;
        if (sceneLayout)
        {
            pd.vertexInput.attributes          = attrs;
            pd.vertexInput.attributeNum        = 2;
            pd.vertexInput.streams             = &stream;
            pd.vertexInput.streamNum           = 1;
            pd.depthStencil.depthTest          = VRI_TRUE;
            pd.depthStencil.depthWrite         = VRI_TRUE;
            pd.depthStencil.depthCompareOp     = VriCompareOp_Less;
            pd.outputMerger.depthStencilFormat = VriFormat_D32_SFLOAT;
        }
        else
        {
            pd.outputMerger.colors   = &ca;
            pd.outputMerger.colorNum = 1;
        }
        VriPipeline*    pipeline = nullptr;
        const VriResult result   = c.CreateGraphicsPipeline(dev, &pd, &pipeline);
        if (pipeline)
            c.DestroyPipeline(pipeline);
        c.DestroyPipelineLayout(layout);
        return result;
    }

    // Hand-written WGSL for the type matching: a structure named `material` and a member named `my_array` are neither
    // a matrix nor an array, and `mat4x4f` is a matrix written with its predeclared alias.
    constexpr char kNamesLikeMatrixAndArray[] = R"(requires immediate_address_space;
struct material
{
    color : vec4<f32>,
};
struct Push
{
    tint : material,
    my_array : vec4<f32>,
};
var<immediate> push : Push;

@vertex
fn vertexMain(@builtin(vertex_index) id : u32) -> @builtin(position) vec4<f32>
{
    let corner = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4<f32>(corner * 2.0 - 1.0 + push.my_array.xy, 0.0, 1.0);
}

@fragment
fn fragmentMain() -> @location(0) vec4<f32>
{
    return push.tint.color;
}
)";
    constexpr char kMatrixAlias[]             = R"(requires immediate_address_space;
struct Push
{
    transform : mat4x4f,
};
var<immediate> push : Push;

@vertex
fn vertexMain(@builtin(vertex_index) id : u32) -> @builtin(position) vec4<f32>
{
    return push.transform * vec4<f32>(f32(id), 0.0, 0.0, 1.0);
}

@fragment
fn fragmentMain() -> @location(0) vec4<f32>
{
    return vec4<f32>(1.0);
}
)";

    bool AnyContains(const std::vector<std::string>& messages, const char* text)
    {
        for (const std::string& m : messages)
        {
            if (m.find(text) != std::string::npos)
                return true;
        }
        return false;
    }

    // What the second recording of RecordTwice sets before its draw.
    enum class SecondRecording
    {
        eNoConstants,     // nothing
        eFirstColumnOnly, // the first 16 of the 64 bytes
    };

    struct RecordTwiceResult
    {
        bool ran         = false;
        bool firstGreen  = false;
        bool secondGreen = false;
    };

    // Records the triangle_push_columns draw into one WebGPU command buffer twice, submitting and reading back the
    // center pixel after each recording. The first recording pushes the identity transform; the second pushes what
    // `second` says. Errors reach `messages`.
    RecordTwiceResult RecordTwice(Messages& messages, SecondRecording second)
    {
        RecordTwiceResult          result;
        const VriCallbackInterface callback {&messages, CollectErrors};
        VriDeviceCreationDesc      dc = vriDefaultDeviceCreationDesc();
        dc.coordinates.clipSpaceY     = VriClipSpaceY_Up;
        dc.graphicsAPI                = VriGraphicsAPI_WebGPU;
        dc.callbackInterface          = &callback;
        VriDevice* dev                = nullptr;
        if (vriCreateDevice(&dc, &dev) != VriResult_Success)
            return result;
        result.ran = true;

        VriCoreInterface c {};
        REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);
        VriQueue* queue = nullptr;
        REQUIRE(c.GetQueue(dev, VriQueueType_Graphics, 0, &queue) == VriResult_Success);

        VriTextureDesc td {};
        td.type                    = VriTextureType_2D;
        td.format                  = VriFormat_RGBA8_UNORM;
        td.width                   = kW;
        td.height                  = kH;
        td.depth                   = 1;
        td.mipNum                  = 1;
        td.layerNum                = 1;
        td.sampleNum               = 1;
        td.usage                   = VriTextureUsage_ColorAttachment | VriTextureUsage_TransferSrc;
        td.memoryLocation          = VriMemoryLocation_Device;
        td.clearValue.color.f32[3] = 1.0f;
        VriTexture* color          = nullptr;
        REQUIRE(c.CreateTexture(dev, &td, &color) == VriResult_Success);
        VriTextureViewDesc cvd {};
        cvd.texture              = color;
        cvd.viewType             = VriTextureViewType_2D;
        cvd.aspect               = VriImageAspect_Color;
        VriDescriptor* colorView = nullptr;
        REQUIRE(c.CreateTextureView(dev, &cvd, &colorView) == VriResult_Success);

        VriBufferDesc rbd {};
        rbd.size           = static_cast<uint64_t>(kW) * kH * 4;
        rbd.usage          = VriBufferUsage_TransferDst;
        rbd.memoryLocation = VriMemoryLocation_HostReadback;
        // One readback buffer per recording: a command buffer WebGPU refuses does not execute, and a new WebGPU buffer
        // is zero, so the second readback cannot show the first recording's pixels.
        VriBuffer* readbacks[2] = {};
        REQUIRE(c.CreateBuffer(dev, &rbd, &readbacks[0]) == VriResult_Success);
        REQUIRE(c.CreateBuffer(dev, &rbd, &readbacks[1]) == VriResult_Success);

        VriPushConstantDesc pcd {};
        pcd.size         = 64;
        pcd.shaderStages = VriShaderStage_Vertex;
        VriPipelineLayoutDesc ld {};
        ld.pushConstants          = &pcd;
        ld.pushConstantNum        = 1;
        ld.shaderStages           = VriShaderStage_Vertex | VriShaderStage_Fragment;
        VriPipelineLayout* layout = nullptr;
        REQUIRE(c.CreatePipelineLayout(dev, &ld, &layout) == VriResult_Success);

        VriShaderDesc sh[2] {};
        sh[0].stage          = VriShaderStage_Vertex;
        sh[0].bytecode       = g_trianglePushColumnsWgsl;
        sh[0].bytecodeSize   = sizeof(g_trianglePushColumnsWgsl);
        sh[0].entryPointName = "vertexMain";
        sh[1].stage          = VriShaderStage_Fragment;
        sh[1].bytecode       = g_trianglePushColumnsWgsl;
        sh[1].bytecodeSize   = sizeof(g_trianglePushColumnsWgsl);
        sh[1].entryPointName = "fragmentMain";
        VriColorAttachmentDesc ca {};
        ca.format         = VriFormat_RGBA8_UNORM;
        ca.colorWriteMask = VriColorWrite_RGBA;
        VriGraphicsPipelineDesc pd {};
        pd.pipelineLayout          = layout;
        pd.shaders                 = sh;
        pd.shaderNum               = 2;
        pd.inputAssembly.topology  = VriPrimitiveTopology_TriangleList;
        pd.rasterization.cullMode  = VriCullMode_None;
        pd.rasterization.lineWidth = 1.0f;
        pd.multisample.sampleNum   = 1;
        pd.outputMerger.colors     = &ca;
        pd.outputMerger.colorNum   = 1;
        VriPipeline* pipeline      = nullptr;
        REQUIRE(c.CreateGraphicsPipeline(dev, &pd, &pipeline) == VriResult_Success);

        VriCommandAllocator* alloc = nullptr;
        REQUIRE(c.CreateCommandAllocator(dev, VriQueueType_Graphics, &alloc) == VriResult_Success);
        VriCommandBuffer* cmd = nullptr;
        REQUIRE(c.CreateCommandBuffer(alloc, &cmd) == VriResult_Success);
        VriFence* fence = nullptr;
        REQUIRE(c.CreateFence(dev, 0, &fence) == VriResult_Success);

        const Mat4 identity = Identity();
        for (uint64_t recording = 1; recording <= 2; ++recording)
        {
            c.ResetCommandAllocator(alloc);
            REQUIRE(c.BeginCommandBuffer(cmd) == VriResult_Success);
            VriTextureBarrierDesc tb {};
            tb.texture       = color;
            tb.before.layout = VriLayout_Undefined;
            tb.before.stages = VriPipelineStage_None;
            tb.after.access  = VriAccess_ColorAttachmentWrite;
            tb.after.layout  = VriLayout_ColorAttachment;
            tb.after.stages  = VriPipelineStage_ColorAttachmentOutput;
            tb.aspect        = VriImageAspect_Color;
            VriBarrierGroupDesc g {};
            g.textures   = &tb;
            g.textureNum = 1;
            c.CmdBarrier(cmd, &g);

            VriAttachmentDesc rt {};
            rt.view                    = colorView;
            rt.loadOp                  = VriAttachmentLoadOp_Clear;
            rt.storeOp                 = VriAttachmentStoreOp_Store;
            rt.clearValue.color.f32[3] = 1.0f;
            VriAttachmentsDesc att {};
            att.colors            = &rt;
            att.colorNum          = 1;
            att.renderArea.width  = kW;
            att.renderArea.height = kH;
            att.layerNum          = 1;
            c.CmdBeginRendering(cmd, &att);
            VriViewport vp {0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
            c.CmdSetViewports(cmd, &vp, 1);
            VriRect sc {0, 0, kW, kH};
            c.CmdSetScissors(cmd, &sc, 1);
            c.CmdSetPipeline(cmd, pipeline);
            c.CmdSetPipelineLayout(cmd, layout);
            if (recording == 1)
                c.CmdSetConstants(cmd, 0, identity.m, sizeof(identity.m));
            else if (second == SecondRecording::eFirstColumnOnly)
                c.CmdSetConstants(cmd, 0, identity.m, sizeof(float) * 4);
            VriDrawDesc draw {};
            draw.vertexNum   = 3;
            draw.instanceNum = 1;
            c.CmdDraw(cmd, &draw);
            c.CmdEndRendering(cmd);

            tb.before       = tb.after;
            tb.after.access = VriAccess_CopySourceRead;
            tb.after.layout = VriLayout_CopySource;
            tb.after.stages = VriPipelineStage_Transfer;
            c.CmdBarrier(cmd, &g);
            VriBufferTextureCopyDesc tc {};
            tc.texture.aspect   = VriImageAspect_Color;
            tc.texture.layerNum = 1;
            VriBuffer* readback = readbacks[recording - 1];
            c.CmdReadbackTextureToBuffer(cmd, readback, color, &tc);
            REQUIRE(c.EndCommandBuffer(cmd) == VriResult_Success);

            VriFenceSubmitDesc signal {};
            signal.fence = fence;
            signal.value = recording;
            VriQueueSubmitDesc submit {};
            submit.commandBuffers   = &cmd;
            submit.commandBufferNum = 1;
            submit.signalFences     = &signal;
            submit.signalFenceNum   = 1;
            c.QueueSubmit(queue, &submit);
            c.Wait(fence, recording);

            const uint8_t* px = static_cast<const uint8_t*>(c.MapBuffer(readback, 0, rbd.size));
            REQUIRE(px != nullptr);
            const uint32_t o     = ((kH / 2) * kW + (kW / 2)) * 4;
            const bool     green = (px[o + 1] == 255 && px[o + 0] < 128 && px[o + 2] < 128);
            c.UnmapBuffer(readback);
            if (recording == 1)
                result.firstGreen = green;
            else
                result.secondGreen = green;
        }

        c.DeviceWaitIdle(dev);
        c.DestroyFence(fence);
        c.DestroyCommandAllocator(alloc);
        c.DestroyPipeline(pipeline);
        c.DestroyPipelineLayout(layout);
        c.DestroyBuffer(readbacks[0]);
        c.DestroyBuffer(readbacks[1]);
        c.DestroyDescriptor(colorView);
        c.DestroyTexture(color);
        vriDestroyDevice(dev);
        return result;
    }
} // namespace

// WebGPU passes push constants as immediate data: at most maxImmediateSize (64) bytes, and no matrices or arrays. A
// pipeline outside those limits is refused with Unsupported and a reason; the controls make sure the check refuses
// nothing else, including a shader with matrices outside its push-constant block.
TEST_CASE("WebGPU refuses push constants that immediate data cannot hold, and only those")
{
    Messages                   messages;
    const VriCallbackInterface callback {&messages, CollectErrors};
    VriDeviceCreationDesc      dc = vriDefaultDeviceCreationDesc();
    dc.graphicsAPI                = VriGraphicsAPI_WebGPU;
    dc.callbackInterface          = &callback;
    VriDevice* dev                = nullptr;
    if (vriCreateDevice(&dc, &dev) != VriResult_Success)
    {
        std::fprintf(stderr, "[pushtest] WebGPU: unavailable (skipped)\n");
        return;
    }
    VriCoreInterface c {};
    REQUIRE(vriGetInterface(dev, VRI_INTERFACE_CORE, sizeof(c), &c) == VriResult_Success);

    // A float4x4: Slang lowers it to a structure holding an array.
    messages.errors.clear();
    CHECK(CreatePushPipeline(c, dev, 64, g_trianglePushWgsl, sizeof(g_trianglePushWgsl)) == VriResult_Unsupported);
    CHECK(AnyContains(messages.errors, "CreateGraphicsPipeline: the shader's push-constant block holds `array<"));

    // An array inside a nested structure.
    messages.errors.clear();
    CHECK(CreatePushPipeline(c, dev, 48, g_pushNestedArrayWgsl, sizeof(g_pushNestedArrayWgsl)) ==
          VriResult_Unsupported);
    CHECK(AnyContains(messages.errors, "CreateGraphicsPipeline: the shader's push-constant block holds `array<"));

    // A matrix written as mat4x4f, the predeclared alias.
    messages.errors.clear();
    CHECK(CreatePushPipeline(c, dev, 64, kMatrixAlias, sizeof(kMatrixAlias)) == VriResult_Unsupported);
    CHECK(AnyContains(messages.errors, "CreateGraphicsPipeline: the shader's push-constant block holds `mat4x4f`"));

    // More bytes than immediate data holds, with a shader the check would otherwise accept.
    messages.errors.clear();
    CHECK(CreatePushPipeline(c, dev, 80, g_trianglePushColumnsWgsl, sizeof(g_trianglePushColumnsWgsl)) ==
          VriResult_Unsupported);
    CHECK(AnyContains(messages.errors, "the push-constant block is 80 bytes; WebGPU immediate data holds at most 64"));

    // Controls: vectors only, vectors pushed beside matrices in a constant buffer, and a structure and a member whose
    // names start like a matrix or an array type. All are created, and WebGPU
    // itself reports no error for them by the time the device is idle.
    messages.errors.clear();
    CHECK(CreatePushPipeline(c, dev, 64, g_trianglePushColumnsWgsl, sizeof(g_trianglePushColumnsWgsl)) ==
          VriResult_Success);
    CHECK(CreatePushPipeline(c, dev, 64, g_shadowDepthWgsl, sizeof(g_shadowDepthWgsl), true) == VriResult_Success);
    CHECK(CreatePushPipeline(c, dev, 32, kNamesLikeMatrixAndArray, sizeof(kNamesLikeMatrixAndArray)) ==
          VriResult_Success);
    c.DeviceWaitIdle(dev);
    for (const std::string& m : messages.errors)
        std::fprintf(stderr, "[pushtest] unexpected WebGPU error: %s\n", m.c_str());
    CHECK(messages.errors.empty());

    vriDestroyDevice(dev);
}

// A recording starts with no push constants. WebGPU sets the block again at every pass start, so a command buffer
// recorded again must not carry the previous recording's block: a draw that sets nothing is a WebGPU validation error
// (Dawn: "Required immediate data ... was not set") and draws nothing, rather than drawing with the old values.
TEST_CASE("WebGPU: a command buffer recorded again does not reuse the previous recording's push constants")
{
    Messages                messages;
    const RecordTwiceResult r = RecordTwice(messages, SecondRecording::eNoConstants);
    if (!r.ran)
    {
        std::fprintf(stderr, "[pushtest] WebGPU: unavailable (skipped)\n");
        return;
    }
    for (const std::string& m : messages.errors)
        std::fprintf(stderr, "[pushtest] WebGPU error after recording without constants: %s\n", m.c_str());
    CHECK(r.firstGreen);
    CHECK_FALSE(r.secondGreen);
    CHECK_FALSE(messages.errors.empty());
    CHECK(AnyContains(messages.errors, "immediate"));
}

// Within one recording a partial update keeps the rest of the block; bytes the recording never set are zero. Only the
// first column of the identity is set again, so the zeroed other columns give w = 0 and the triangle disappears;
// the previous recording's columns would draw it again.
TEST_CASE("WebGPU: a partial push-constant update in a new recording leaves the other bytes zero")
{
    Messages                messages;
    const RecordTwiceResult r = RecordTwice(messages, SecondRecording::eFirstColumnOnly);
    if (!r.ran)
    {
        std::fprintf(stderr, "[pushtest] WebGPU: unavailable (skipped)\n");
        return;
    }
    for (const std::string& m : messages.errors)
        std::fprintf(stderr, "[pushtest] unexpected WebGPU error: %s\n", m.c_str());
    CHECK(r.firstGreen);
    CHECK_FALSE(r.secondGreen);
    CHECK(messages.errors.empty());
}
