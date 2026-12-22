-- External dependencies for VRI.
-- Versions/choices are aligned with the libvultra / vshadersystem ecosystem
-- (same my-xmake-repo) so VRI can be adopted by libvultra later.

-- Tests
if has_config("vri_build_tests") then
    add_requires("doctest 2.4.12")
end

-- Vulkan backend (MVP / reference backend). Not available on wasm (VMA is unsupported
-- there), so guard on the platform too: that way a sticky `--vri_backend_vulkan=y` left
-- over from a desktop config can't pull these packages when you `xmake f -p wasm`.
if has_config("vri_backend_vulkan") and not is_plat("wasm") then
    add_requires("vulkan-headers 1.4.335")
    -- The backend uses the C VMA (vk_mem_alloc.h), not the C++ wrapper. The -hpp
    -- package (v3.2.1) fails to compile against vulkan-headers 1.4.335
    -- (vk::ValidationFailedEXTError was removed in newer vulkan-hpp).
    add_requires("vulkan-memory-allocator v3.3.0")
    -- volk loads every Vulkan entry point at run time, so VRI never links the loader: Android's
    -- libvulkan.so exports Vulkan 1.1+ functions only from API 28-33, and a direct link would
    -- leave a library built for a lower API with undefined symbols there. The implementation is
    -- compiled into VRI (source/backend_vk/volk_impl.cpp) in the volk:: namespace.
    add_requires("volk 1.4.335+0", {configs = {header_only = true}})
end

-- WebGPU backend: Dawn, built by webgpu-sdk as one static library (desktop); emdawnwebgpu in the browser
if has_config("vri_backend_wgpu") then
    add_requires("webgpu-sdk v0.2.1")
end

-- SPIRV-Cross is required by any backend that transpiles VRI's SPIR-V IR: the GL
-- family (SPIR-V -> GLSL/ESSL) and the native Metal backend (SPIR-V -> MSL). It
-- must be required whenever EITHER is enabled - the Metal backend add_packages()es
-- it in source/xmake.lua, which is a no-op (missing include -> spirv_msl.hpp not
-- found) unless the package is required here.
-- On wasm the GL loader (WebGL2) and GLFW come from Emscripten ports, so glad/glfw
-- packages are native-only.
if has_config("vri_backend_gl") or has_config("vri_backend_metal") then
    -- Pin a recent spirv-cross: 1.3.268 emits invalid tessellation-control GLSL
    -- (non-array output, not indexed by gl_InvocationID); vulkan-sdk-1.4.335 fixes it.
    add_requires("spirv-cross vulkan-sdk-1.4.335")
    -- glad (GL loader) is needed for every desktop-GL build (Windows/macOS/Linux-desktop);
    -- the native OpenGL ES build uses system GLES headers instead. glfw provides the context
    -- on Windows/macOS only - Linux (both desktop GL and GLES) uses EGL directly, no glfw.
    -- GL-only: the Metal backend shares spirv-cross above but needs neither loader.
    if has_config("vri_backend_gl") and not is_plat("wasm", "android") then
        if not has_config("vri_backend_gl_es") then
            add_requires("glad v0.1.36", {configs = {profile = "core", api = "gl=4.6"}})
            if is_plat("macosx") then
                -- glad runs Python as a host generator, not as an embedded library.
                add_requireconfs("glad.python", {kind = "binary", system = true})
            end
        end
        if not is_plat("linux") then
            add_requires("glfw 3.4")
        end
    end
end

-- Direct3D 12 backend: the DirectX Agility SDK headers expose modern D3D12 the
-- stock Windows SDK lacks (DXR 1.2 / opacity micromaps, mesh shaders, VRS). Only
-- needed when the D3D12 backend is built (Windows). dxgi/d3d12/d3dcompiler libs
-- themselves come from the system (add_syslinks in source/xmake.lua).
if has_config("vri_backend_d3d12") and is_plat("windows") then
    add_requires("directx12-agility 1.618.1")
    if has_config("vri_d3d12_nvapi") and is_arch("x64") then
        add_requires("nvapi 2025.12.18")
    end
end

-- Examples windowing (matches libvultra)
if has_config("vri_build_examples") then
    -- Android hosts the examples in GameActivity (examples/common/android_main.cpp) instead of SDL3.
    if is_plat("android") then
        add_requires("game-activity 4.4.2")
    else
        add_requires("libsdl3 3.4.0")
    end
    -- Dear ImGui for the examples' UI. The examples draw ImDrawData through VRI
    -- (examples/common/imgui_vri.h), so we don't need an imgui render backend - only the
    -- core, plus the SDL3 *input/platform* backend on desktop. On wasm and Android the host feeds
    -- ImGuiIO itself. The -docking variant adds docking + the multi-viewport platform API.
    if is_plat("wasm", "android") then
        add_requires("imgui v1.92.5-docking")
    else
        add_requires("imgui v1.92.5-docking", {configs = {sdl3 = true}})
    end
    -- glTF model loading for example-raytracing/pathtracer (examples/common/gltf_model.h).
    -- Header-only, the same tinygltf library Sascha Willems' Vulkan-Examples use. Needed on every
    -- platform now that those examples render on WebGPU too via the compute-BVH software fallback.
    add_requires("tinygltf v2.9.7")
end

-- Host tools: vri-shaderc links the Slang compiler bundled with the Vulkan SDK
-- (prebuilt) via the `slangsdk` rule, driving it in-process rather than building
-- Slang from source or shelling out to slangc.
