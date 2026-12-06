target("example-shadowmapping")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")

    -- for the shared Slang-compiled shader headers under tests/shaders
    add_includedirs("$(projectdir)")

    add_files("main.cpp")
    add_packages("imgui") -- ImGui UI (drawn through VRI by examples/common/imgui_vri.h)

    if is_plat("wasm") then
        -- Web build: GLFW (Emscripten port) for windowing, ASYNCIFY for WebGPU's async
        -- device/adapter/map. Emitted as a .html so emrun can host it. No assets to preload
        -- (geometry is procedural; the shadow map is generated at runtime).
        set_extension(".html")
        add_ldflags("-sASYNCIFY", "-sALLOW_MEMORY_GROWTH=1", "-sEXIT_RUNTIME=1", "-fwasm-exceptions", "--emrun", {force = true})
        add_ldflags("--shell-file=" .. path.join(os.scriptdir(), "..", "common", "shell.html"), {force = true}) -- Bevy-style page
    elseif is_plat("android") then
        add_rules("vri.android_example") -- a GameActivity library; `xmake apk example-shadowmapping` packages it
    else
        add_packages("libsdl3")
    end
target_end()
