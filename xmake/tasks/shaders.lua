-- `xmake shaders` - compile the test .slang shaders to embedded SPIR-V headers
-- using the in-process vri-shaderc tool (which links the Slang compiler library).
-- The headers are committed and #included by the tests/examples.

task("shaders")
    set_menu {
        usage = "xmake shaders",
        description = "Compile test .slang shaders to embedded SPIR-V headers via vri-shaderc.",
        options = {}
    }
    on_run(function ()
        -- snake_case file stem -> g_camelCaseSpv
        local function camel(name)
            local parts = name:split("_", {plain = true})
            local s = ""
            for i, p in ipairs(parts) do
                s = (i == 1) and p or (s .. p:sub(1, 1):upper() .. p:sub(2))
            end
            return s
        end

        -- make sure the tool is built, then locate the freshest executable
        os.execv(os.programfile(), {"build", "vri-shaderc"})
        local ext = is_host("windows") and ".exe" or ""
        local matches = os.files(path.join(os.projectdir(), "build", "**", "vri-shaderc" .. ext))
        assert(#matches > 0, "vri-shaderc not built - enable the vri_build_tools option")
        local exe = matches[1]
        for _, m in ipairs(matches) do
            if os.mtime(m) > os.mtime(exe) then exe = m end
        end

        -- All shaders live under shaders/, split by owner: lib (library-internal, e.g. the built-in
        -- ImGui renderer), examples (example-only), tests (test-only), and common (shared by tests +
        -- examples). Each header is emitted next to its .slang.
        local dirs = {
            path.join(os.projectdir(), "shaders", "lib"),
            path.join(os.projectdir(), "shaders", "examples"),
            path.join(os.projectdir(), "shaders", "tests"),
            path.join(os.projectdir(), "shaders", "common"),
        }
        local slangs = {}
        for _, d in ipairs(dirs) do
            for _, s in ipairs(os.files(path.join(d, "*.slang"))) do
                table.insert(slangs, s)
            end
        end
        if #slangs == 0 then
            cprint("${yellow}[shaders]${clear} no .slang files found")
            return
        end

        -- Targets a shader compiles to but that nothing uses, so the task does not emit them; every header it
        -- emits is one the repository keeps. A target that fails to compile is reported as unsupported instead.
        local unusedTargets = {
            -- Metal-only tests (test_buffer_dimensions_metal, test_msl_builtin_names_metal).
            buffer_dimensions = {dxbc = "Metal-only test", wgsl = "Metal-only test"},
            msl_builtin_names = {dxbc = "Metal-only test", wgsl = "Metal-only test"},
            -- test_coordinate_rendering draws on Direct3D 12 with the DXIL build.
            conventions = {dxbc = "Direct3D 12 uses the DXIL build"},
            -- test_multiview_xbackend pairs it with the SM 6.1 DXIL vertex shader; WebGPU has no multiview.
            multiview_frag = {dxbc = "Direct3D 12 uses the DXIL build", wgsl = "WebGPU has no multiview"},
            -- test_texture_xbackend samples the texture array on Vulkan, WebGPU and OpenGL only.
            triangle_tex_array = {dxbc = "the texture-array case does not run on Direct3D 12"},
            -- test_texelfetch_xbackend builds its pipeline on Vulkan and OpenGL only.
            triangle_texelfetch = {dxbc = "test runs on Vulkan and OpenGL", wgsl = "test runs on Vulkan and OpenGL"},
            -- examples/descriptorindexing falls back to arraytex where bindless is not granted, as on WebGPU.
            descriptorindexing = {wgsl = "WebGPU uses the arraytex fallback"},
            -- test_storage_d3d12 runs these compute shaders on Direct3D 12 only.
            mip_reduce = {wgsl = "Direct3D 12-only test"},
            sample_filter = {wgsl = "Direct3D 12-only test"},
            storage_constant = {wgsl = "Direct3D 12-only test"},
            storage_write = {wgsl = "Direct3D 12-only test"},
            storage_write_3d = {wgsl = "Direct3D 12-only test"},
            storage_write_array = {wgsl = "Direct3D 12-only test"},
            structured_read = {wgsl = "Direct3D 12-only test"},
            two_sets = {wgsl = "Direct3D 12-only test"},
            -- test_pushconstant_xbackend only checks that WebGPU refuses its push-constant block.
            push_nested_array = {spirv = "WebGPU-only refusal test", dxbc = "WebGPU-only refusal test"},
        }

        local stem = camel
        local generated = 0
        local skipped = 0
        for _, slang in ipairs(slangs) do
            local base = path.basename(slang)
            local dir  = path.directory(slang) -- emit each header beside its .slang
            -- A module with no [shader(...)] entry point (e.g. lib/coordinates.slang) is only #included by others.
            if not io.readfile(slang):find("[shader(", 1, true) then
                cprint("${yellow}[shaders]${clear} %s skipped: no [shader(...)] entry point (a module for #include)", path.filename(slang))
                skipped = skipped + 1
                goto continue
            end
            generated = generated + 1
            do -- its own block, so the goto above does not jump into the scope of these locals
                -- SPIR-V (Vulkan) + WGSL (WebGPU) from the same Slang source
                local spvHeader = path.join(dir, base .. "_spv.h")
                local spvVar = "g_" .. stem(base) .. "Spv"
                local spvArgs = {slang, "-o", spvHeader, "--var", spvVar, "--target", "spirv"}
                if base == "neural_inference" or base == "mlp_image" then
                    table.insert(spvArgs, "--capability")
                    table.insert(spvArgs, "spvCooperativeVectorNV")
                end
                local spvUnused = unusedTargets[base] and unusedTargets[base].spirv
                local spvShown = spvUnused and ("no SPIR-V: not used, " .. spvUnused) or path.filename(spvHeader)
                if not spvUnused then
                    os.runv(exe, spvArgs)
                end

                -- WGSL is best-effort: WebGPU has no geometry/tessellation stages, so
                -- those shaders only produce SPIR-V (consumed by Vulkan + desktop GL).
                local wgslHeader = path.join(dir, base .. "_wgsl.h")
                local wgslVar = "g_" .. stem(base) .. "Wgsl"
                local wgslUnused = unusedTargets[base] and unusedTargets[base].wgsl
                local ok = not wgslUnused and try { function() os.runv(exe, {slang, "-o", wgslHeader, "--var", wgslVar, "--target", "wgsl"}) return true end }
                if wgslUnused then
                    cprint("${yellow}[shaders]${clear} %s -> %s (no WGSL: not used, %s)", path.filename(slang), spvShown, wgslUnused)
                elseif ok then
                    cprint("${green}[shaders]${clear} %s -> %s + %s", path.filename(slang), spvShown, path.filename(wgslHeader))
                else
                    cprint("${yellow}[shaders]${clear} %s -> %s (no WGSL: unsupported stage)", path.filename(slang), spvShown)
                end

                -- DXBC (Direct3D 12) is Windows-host only (Slang shells to fxc) and best-effort.
                -- Emits per-stage byte arrays g_<name>DxbcVS/PS/... (see vri-shaderc --target dxbc).
                if is_host("windows") then
                    local dxbcHeader = path.join(dir, base .. "_dxbc.h")
                    local dxbcVar = "g_" .. stem(base) .. "Dxbc"
                    local dxbcUnused = unusedTargets[base] and unusedTargets[base].dxbc
                    local dok = not dxbcUnused and try { function() os.runv(exe, {slang, "-o", dxbcHeader, "--var", dxbcVar, "--target", "dxbc"}) return true end }
                    if dxbcUnused then
                        cprint("${yellow}[shaders]${clear}   (no DXBC for %s: not used, %s)", path.filename(slang), dxbcUnused)
                    elseif dok then
                        cprint("${green}[shaders]${clear}   + %s", path.filename(dxbcHeader))
                    else
                        cprint("${yellow}[shaders]${clear}   (no DXBC for %s: unsupported stage)", path.filename(slang))
                    end

                    -- DXIL (SM6.x) for shaders D3D12 needs as DXIL: mesh shaders (sm_6_5)
                    -- and DXR ray tracing (lib_6_3, one library w/ all RT entry points).
                    -- DXBC (FXC, sm_5_1) cannot express these stages, hence DXIL.
                    -- multiview_vert reads SV_ViewID (D3D12 ViewInstancing) which needs SM6.1; the paired
                    -- fragment carries no ViewID so plain sm_6_0 suffices.
                    -- conventions: the coordinate-convention test draws with DXIL on D3D12 (sm_6_0);
                    -- atomic_int64: 64-bit atomics on buffers need Shader Model 6.6.
                    local dxilProfiles = { triangle_mesh = "sm_6_5", rt_triangle = "lib_6_3", rt_gltf = "lib_6_5", rt_gltf_rayquery = "cs_6_5", rt_gltf_software = "cs_6_5", rt_pathtrace = "cs_6_5", rt_pathtrace_software = "cs_6_5", mesh_frag = "sm_6_0", rayquery = "cs_6_5", rt_rayquery = "cs_6_5", barycentric = "sm_6_1", conventions = "sm_6_0", atomic_int64 = "cs_6_6", triangle_vbuf = "sm_6_0", barywire = "sm_6_1", wave = "cs_6_0", wave_vis = "cs_6_0", multiview_vert = "sm_6_1", multiview_frag = "sm_6_0" }
                    local prof = dxilProfiles[base]
                    if prof then
                        local dxilHeader = path.join(dir, base .. "_dxil.h")
                        local dxilVar = "g_" .. stem(base) .. "Dxil"
                        local xok = try { function() os.runv(exe, {slang, "-o", dxilHeader, "--var", dxilVar, "--target", "dxil", "--profile", prof}) return true end }
                        if xok then
                            cprint("${green}[shaders]${clear}   + %s (%s)", path.filename(dxilHeader), prof)
                        else
                            cprint("${yellow}[shaders]${clear}   (no DXIL for %s)", path.filename(slang))
                        end
                    end
                end
            end
            ::continue::
        end
        cprint("${green}[shaders]${clear} generated %d shaders, skipped %d modules", generated, skipped)
    end)
task_end()
