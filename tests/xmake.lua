-- VRI tests. Includes a pure C translation unit so the public headers are
-- guaranteed to stay C-clean.

target("vri-tests")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")
    add_packages("doctest")

    -- shaders are included as "shaders/<owner>/X.h" (tests/ or common/) from the repo root.
    add_includedirs("$(projectdir)")

    -- internal headers, so backend-neutral core utilities (e.g. core/conversion_map.h)
    -- can be unit-tested directly without pulling in a backend.
    add_includedirs("$(projectdir)/source")

    add_files("test_main.cpp")
    add_files("test_api_usage.cpp")
    add_files("test_device_async.cpp")       -- vriCreateDeviceAsync off the browser
    add_files("test_map_async_xbackend.cpp") -- MapBufferAsync off the browser
    add_files("test_queue_wait_xbackend.cpp") -- a submission waiting on an earlier one is ordered on the GPU
    add_files("test_validation_state_xbackend.cpp") -- VriDeviceDesc::nativeValidation and its warning
    add_files("test_enabled_features_xbackend.cpp") -- enabledFeatures is the grant on every backend
    add_files("test_coordinates.cpp")
    add_files("test_coordinate_rendering.cpp")
    add_files("test_coordinates_c.c", {languages = "c11"})
    add_files("test_timeline_xbackend.cpp")
    add_files("test_timeline_c.c", {languages = "c11"})
    add_files("test_conversion_map.cpp")      -- shared enum/flag conversion skeleton (backend-neutral)
    add_files("test_formatsupport_xbackend.cpp") -- GetFormatSupport answers per format, not from a constant
    add_files("test_resource_desc_xbackend.cpp") -- invalid buffer/texture descriptions refused alike everywhere
    add_files("test_cube_array_xbackend.cpp") -- a CubeArray of two cubes holds twelve distinct layer-faces
    add_files("test_texture_types_gl.cpp")    -- GL refuses 1D, multisample-array and (on GLES) cube-array textures
    add_files("test_gl_then_webgpu_xbackend.cpp") -- a GL device survives creating a WebGPU device
    add_files("test_layer_attachments_xbackend.cpp") -- one array layer or cube face as render target and copy end
    add_files("test_texture_copy_regions_xbackend.cpp") -- CmdCopyTexture follows its region on every backend
    add_files("test_compressed_formats_xbackend.cpp") -- sRGB/signed BC, ETC2 and ASTC formats
    add_files("test_validation.cpp")          -- VRI Validation layer catches misuse
    add_files("test_buffer_dimensions_metal.cpp")
    add_files("test_msl_builtin_names_metal.cpp") -- SPIR-V functions named after MSL built-ins stay unambiguous
    add_files("test_descriptor_xbackend.cpp") -- runs on whichever backends are enabled
    add_files("test_texture_xbackend.cpp")    -- sampled-texture (separate texture+sampler) parity
    add_files("test_texelfetch_xbackend.cpp") -- texelFetch on a sampler-less integer texture (GL dummy sampler)
    add_files("test_vertex_xbackend.cpp")     -- vertex-buffer + indexed-draw parity
    add_files("test_pushconstant_xbackend.cpp") -- push constants as float4 columns and as a float4x4; WebGPU limits
    add_files("test_depth_xbackend.cpp")      -- depth attachment + depth-test parity
    add_files("test_blend_xbackend.cpp")      -- alpha-blending parity
    add_files("test_cull_xbackend.cpp")       -- back-face culling + winding parity
    add_files("test_mrt_xbackend.cpp")        -- multiple render targets parity
    add_files("test_instance_xbackend.cpp")   -- instanced draw + SV_InstanceID parity
    add_files("test_baseoffset_xbackend.cpp")  -- base-vertex parity (vertexOffset honored, not silently dropped)
    add_files("test_indirect_xbackend.cpp")    -- indirect draw (CmdDrawIndirect reads args from a buffer)
    add_files("test_scissor_xbackend.cpp")    -- scissor-rect clipping parity
    add_files("test_stencil_xbackend.cpp")    -- stencil write/test (front/back ops, masks, ref)
    add_files("test_msaa_xbackend.cpp")       -- 4x MSAA + resolve (antialiased edges)
    add_files("test_mipmap_xbackend.cpp")     -- per-mip upload + mip-range view sampling
    add_files("test_compute_xbackend.cpp")    -- compute pipeline + dispatch + storage buffer
    add_files("test_compute_push_constant_xbackend.cpp") -- compute push constants, direct and indirect dispatch
    add_files("test_async_compute_xbackend.cpp") -- compute queue + cross-queue timeline-fence sync
    add_files("test_async_compute_queue_xbackend.cpp") -- hasAsyncComputeQueue matches the native queues
    add_files("test_geometry_xbackend.cpp")   -- legacy geometry shader (gated where absent)
    add_files("test_tessellation_xbackend.cpp") -- legacy tessellation hull/domain (gated where absent)
    add_files("test_coordsys_xbackend.cpp")   -- Y-up coordinate parity across backends
    add_files("test_rayquery_xbackend.cpp")   -- inline ray tracing (VK ray_query + DXR 1.1) in compute
    add_files("test_consrast_xbackend.cpp")   -- conservative rasterization (VK EXT + D3D12 tier)
    add_files("test_barycentric_xbackend.cpp")-- fragment-shader barycentrics (VK KHR + D3D12 SM6.1)
    add_files("test_bordercolor_xbackend.cpp")-- custom sampler border color (VK EXT + D3D12 native)
    add_files("test_wave_xbackend.cpp")       -- subgroup/wave ops (VK subgroups + D3D12 SM6.0)
    add_files("test_cube_xbackend.cpp")       -- examples/cube regression: MVP + sampled texture
    add_files("test_instancing_xbackend.cpp") -- per-instance vertex stream (instanced matrices)
    add_files("test_query_xbackend.cpp")      -- GPU timestamp query pools (VK + D3D12 + Metal + WebGPU + GL)
    add_files("test_occlusion_xbackend.cpp")  -- occlusion queries (VK + D3D12 + Metal + GL)
    add_files("test_pipelinestats_xbackend.cpp") -- pipeline-statistics queries (VK + D3D12)
    add_files("test_ascompaction_xbackend.cpp") -- ray-tracing AS compaction (VK + D3D12)
    add_files("test_imgui_xbackend.cpp")      -- built-in Dear ImGui renderer (VRI_INTERFACE_IMGUI)
    add_files("test_pipelinecache_xbackend.cpp") -- serializable pipeline cache (VK + D3D12 + Metal + GL)
    add_files("test_indirectcount_xbackend.cpp") -- draw-indirect-count (GPU draw count from a buffer)
    add_files("test_videomemory_xbackend.cpp") -- live VRAM budget/usage query
    add_files("test_explicitmemory_xbackend.cpp") -- explicit placed-resource memory (AllocateMemory + BindMemory)
    add_files("test_clearstorage_xbackend.cpp") -- clear storage buffer (fill with a uint32)
    add_files("test_attachment_views_many_xbackend.cpp") -- sampled views hold no attachment descriptor
    add_files("test_buffertexture_copy_xbackend.cpp") -- buffer <-> texture copies with padded rows and slices
    add_files("test_gl_compressed.cpp") -- GL block-compressed upload, sampling and readback refusal
    add_files("test_atomic_int64_xbackend.cpp") -- 64-bit atomics on storage buffers (Vulkan, D3D12)
    add_files("test_clear_texture_metal.cpp")
    add_files("test_clearstoragetex_xbackend.cpp") -- clear storage texture (to a color)
    add_files("test_multiview_xbackend.cpp") -- multiview single-pass layered rendering (viewMask)
    add_files("test_neversilent_xbackend.cpp") -- never-silent contract: no silent no-ops (DX12 CmdCopyTexture/CmdDispatchIndirect)
    add_files("test_debuggroup_xbackend.cpp") -- debug-group markers (DX12 PIX BeginEvent/EndEvent) wrap work without corrupting it
    add_files("test_srgb_target_xbackend.cpp") -- rendering into sRGB textures stores encoded bytes everywhere
    add_files("test_msaa_srgb_resolve_xbackend.cpp") -- sRGB MSAA resolves average in linear space everywhere
    add_files("test_steady_state_allocations_xbackend.cpp") -- a warmed-up frame of per-frame commands allocates nothing
    add_files("c_clean_check.c")
    if is_plat("windows") then
        add_files("test_swapchain_formats_xbackend.cpp") -- unpresentable swapchain formats on hidden Win32 windows
        add_files("test_swapchain_texture_model_xbackend.cpp") -- GetSwapChainTextureModel matches the textures
        add_syslinks("user32")
    end
    if has_config("vri_backend_vulkan") then
        add_packages("vulkan-headers") -- device-creation extension regression uses native Vulkan types
        -- That regression also calls Vulkan itself; libvri opens the loader at run time instead.
        add_rules("vulkansdk")
        add_packages("volk") -- the backend headers included by the white-box tests
        add_files("test_triangle_vk.cpp")
        add_files("test_core_phase2_vk.cpp")
        add_files("test_features_vk.cpp")
        add_files("test_cooperative_vector_vk.cpp")
        add_files("test_cooperative_vector_c.c", {languages = "c11"})
        add_cflags("-fshort-enums", {tools = {"gcc", "clang"}})
        add_files("test_debugutils_vk.cpp")
        add_files("test_swapchain_caps_vk.cpp") -- swapchain fields chosen from surface capabilities
        add_files("test_devices_vk.cpp")      -- per-device entry points across instances
        add_packages("vulkan-memory-allocator")
        add_files("test_vrs_vk.cpp")          -- variable rate shading (VK_KHR_fragment_shading_rate)
        add_files("test_meshshader_vk.cpp")   -- mesh shaders (VK_EXT_mesh_shader)
        add_files("test_raytracing_vk.cpp")   -- ray tracing (KHR accel struct + RT pipeline)
        add_files("test_bindless_vk.cpp")     -- bindless textures (descriptor indexing)
        add_files("test_omm_vk.cpp")          -- opacity micromaps (VK_EXT_opacity_micromap)
        add_files("test_external_vk.cpp")     -- external memory/semaphore export (CUDA interop seam)
        if is_plat("windows") then
            add_files("test_swapchain_vk.cpp") -- present ordering and format refusal on a hidden Win32 window
            add_syslinks("user32")
        end
    end
    if has_config("vri_backend_wgpu") then
        add_files("test_device_wgpu.cpp")
        add_files("test_fence_destroy_wgpu.cpp") -- a fence destroyed with its submission in flight
        add_files("test_triangle_wgpu.cpp")
        add_files("test_compute_storage_wgpu.cpp")
        add_files("test_compressed_copy_wgpu.cpp")
        if is_plat("windows") then
            add_files("test_lifetime_wgpu.cpp") -- destroying a device leaves no WebGPU object holding it
            add_syslinks("d3d12", "dxgi")
        end
    end
    if has_config("vri_backend_gl") then
        add_files("test_device_gl.cpp")
    end
    if has_config("vri_backend_d3d12") then
        add_files("test_device_d3d12.cpp")
        if is_plat("windows") then
            add_files("test_timed_wait_d3d12.cpp") -- host wait policy, no GPU required
            add_files("test_swapchain_d3d12.cpp") -- sRGB swapchain on a hidden Win32 window
            add_files("test_storage_d3d12.cpp")   -- compute storage textures under GPU-based validation
            add_files("test_lifetime_d3d12.cpp")  -- destroying a device leaves no native object holding it
            add_syslinks("user32", "d3d12", "dxgi")
        end
        add_files("test_clear_d3d12.cpp")
        add_files("test_triangle_d3d12.cpp")
        add_files("test_vertex_d3d12.cpp")
        add_files("test_ubo_d3d12.cpp")
        add_files("test_texture_d3d12.cpp")
        add_files("test_formats_d3d12.cpp")   -- DXGI format mapping; unmapped formats are errors
        add_files("test_copy_d3d12.cpp")      -- buffer copies into a buffer in a read state
        add_files("test_attachment_layers_d3d12.cpp") -- render-target views of single array layers
        add_files("test_attachment_views_d3d12.cpp")  -- every live attachment view has its own descriptor
        add_files("test_bc_upload_d3d12.cpp")
        add_files("test_depth_d3d12.cpp")
        add_files("test_msaa_d3d12.cpp")
        add_files("test_vrs_d3d12.cpp")       -- variable rate shading (RSSetShadingRate)
        add_files("test_meshshader_d3d12.cpp")-- mesh shaders (DispatchMesh, DXIL)
        add_files("test_raytracing_d3d12.cpp")-- DXR ray tracing (state object + AS + DispatchRays)
        add_files("test_omm_d3d12.cpp")       -- opacity micromap: explicit "unsupported" contract
        add_files("test_external_d3d12.cpp")  -- external memory/fence export (CUDA interop seam)
    end
    if has_config("vri_backend_metal") then
        add_files("test_bindless_mtl.cpp")    -- bindless textures past the direct argument-table limit
        add_files("test_meshshader_mtl.cpp")  -- mesh shaders (MTLMeshRenderPipeline, MSL via SPIRV-Cross)
        add_files("test_vrs_mtl.cpp")         -- variable rate shading: explicit "unsupported" contract
        add_files("test_omm_mtl.cpp")         -- opacity micromap: explicit "unsupported" contract
    end

    add_tests("default")
target_end()
