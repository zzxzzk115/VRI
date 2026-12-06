-- Emscripten end-to-end tests (the wasm counterpart of the desktop `tests`). Only
-- meaningful on -p wasm; built explicitly (set_default(false)) and graded by emrun.

-- WebGL2 (GL backend) headless triangle/feature suite.
if has_config("vri_backend_gl") then
target("vri-webgl-triangle")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")
    add_includedirs("$(projectdir)") -- shaders are included as "shaders/<owner>/X.h" from the repo root
    add_files("webgl_triangle.cpp")
    add_files("../test_timeline_c.c", {languages = "c11"})

    -- Emit a .html (+ .js + .wasm) so emrun can host it; --emrun pipes the page's
    -- stdout/exit code back to the terminal for a headless grade. WebGL2 + GLFW3
    -- port flags arrive transitively from the vri target (public ldflags).
    -- ASYNCIFY: the suite waits on fences without a bound, and a WebGL sync object
    -- signals only once the page yields to the browser.
    set_extension(".html")
    add_ldflags("-sEXIT_RUNTIME=1", "-sALLOW_MEMORY_GROWTH=1", "-sASYNCIFY", "--emrun", {force = true})
    -- Emscripten 6.0.2 turned GROWABLE_ARRAYBUFFERS on under ALLOW_MEMORY_GROWTH
    -- (6.0.3 reverted the default to off); on Chrome 149/150 that path breaks this
    -- page (hang after resources-created). Opt out until the resizable-ArrayBuffer
    -- path is stable.
    add_ldflags("-sGROWABLE_ARRAYBUFFERS=0", {force = true})
    -- WebAssembly exception handling, which VRI is compiled with (see the root xmake.lua),
    -- plus assertions so a runtime abort prints a real message instead of "Aborted(undefined)".
    add_ldflags("-fwasm-exceptions", "-sASSERTIONS=2", {force = true})
target_end()
end

-- Browser WebGPU (WebGPU backend) headless triangle.
if has_config("vri_backend_wgpu") then
target("vri-webgpu-triangle")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")
    add_includedirs("$(projectdir)") -- shaders are included as "shaders/<owner>/X.h" from the repo root
    add_includedirs("$(projectdir)/source") -- internal completion lifetime regression
    add_cxxflags("--use-port=emdawnwebgpu", {force = true}) -- probe includes native WebGPU declarations
    add_files("webgpu_triangle.cpp")
    add_files("../test_timeline_c.c", {languages = "c11"})

    set_extension(".html")
    -- ASYNCIFY: the backend yields with emscripten_sleep while the browser resolves
    -- the async WebGPU adapter/device/buffer-map promises.
    add_ldflags("-sEXIT_RUNTIME=1", "-sALLOW_MEMORY_GROWTH=1", "-sASYNCIFY", "--emrun", {force = true})
    -- Same GROWABLE_ARRAYBUFFERS opt-out as vri-webgl-triangle (the Emscripten 6.0.2
    -- default); here the page died right after device-created.
    add_ldflags("-sGROWABLE_ARRAYBUFFERS=0", {force = true})
    add_ldflags("-fwasm-exceptions", "-sASSERTIONS=2", {force = true})
target_end()
end

-- Device creation where the browser's WebGPU is missing or fails: needs both backends, since
-- VriGraphicsAPI_Auto falls back from WebGPU to WebGL.
if has_config("vri_backend_wgpu") and has_config("vri_backend_gl") then
target("vri-web-no-webgpu")
    set_kind("binary")
    set_languages("cxx23")
    set_default(false)

    add_deps("vri")
    add_files("no_webgpu.cpp")

    set_extension(".html")
    -- ASYNCIFY: the page waits for vriCreateDeviceAsync's callback with emscripten_sleep, and
    -- vriCreateDevice creates a browser WebGPU device only with it.
    add_ldflags("-sEXIT_RUNTIME=1", "-sALLOW_MEMORY_GROWTH=1", "-sASYNCIFY", "--emrun", {force = true})
    add_ldflags("-fwasm-exceptions", "-sASSERTIONS=2", {force = true})
target_end()
end
