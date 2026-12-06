target("example-instancing")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")

    -- for the shared Slang-compiled shader headers under tests/shaders
    add_includedirs("$(projectdir)")

    add_files("main.cpp")
    add_packages("imgui") -- ImGui UI (drawn through VRI by examples/common/imgui_vri.h)

    if is_plat("wasm") then
        -- Web build: GLFW windowing, ASYNCIFY (WebGPU), -fwasm-exceptions (spirv-cross), and the
        -- cube example's .ktx baked into MEMFS via --preload-file (libvultra-style).
        set_extension(".html")
        add_ldflags("-sASYNCIFY", "-sALLOW_MEMORY_GROWTH=1", "-sEXIT_RUNTIME=1", "-fwasm-exceptions", "--emrun", {force = true})
        add_ldflags("--shell-file=" .. path.join(os.scriptdir(), "..", "common", "shell.html"), {force = true}) -- Bevy-style page
        add_ldflags("--preload-file=" .. path.join(os.scriptdir(), "..", "cube", "assets", "metalplate01_rgba.ktx") .. "@/metalplate01_rgba.ktx", {force = true})
    elseif is_plat("android") then
        add_rules("vri.android_example") -- a GameActivity library; `xmake apk example-instancing` packages it
        add_values("vri.android_assets", path.join(os.scriptdir(), "..", "cube", "assets", "metalplate01_rgba.ktx"))
    else
        add_packages("libsdl3")
        -- reuse the cube example's texture (no asset duplication); copy next to the exe
        after_build(function (target)
            os.cp(path.join(os.scriptdir(), "..", "cube", "assets", "metalplate01_rgba.ktx"), target:targetdir())
        end)
    end
target_end()
