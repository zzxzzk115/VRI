# VRI — Feature & backend details

Detailed notes on how VRI implements each feature across backends — the fallbacks, caveats, and
the native extension each path uses. For the at-a-glance support matrix, see the
[feature support table](README.md#feature-support) in the README. For the thread-safety contract
(which calls may run concurrently and where the caller must synchronize), see
[docs/threading.md](docs/threading.md).

## For NRI users

VRI shares NRI's explicit programming model, not its complete API. This comparison uses
[NRI revision `79d76a9`](https://github.com/NVIDIA-RTX/NRI/tree/79d76a9a78689ef58ee7962b1d8ed7e7a3efe18d)
(header version 190). NRI evolves independently; matching names do not establish matching signatures or capabilities.

| Area | Familiar model | VRI difference |
| --- | --- | --- |
| Dispatch and objects | Create a device, query a sized interface table, use opaque handles. | C declarations use `Vri*` types and pointer parameters; the C++ wrapper is optional. Function-table layout is not NRI-compatible. |
| Command allocation | CommandAllocator owns command-recording storage. | `CreateCommandAllocator` takes a device and queue type, rather than NRI's queue. |
| Resources and memory | Texture/Buffer descriptors, memory locations and explicit binding. | `CreateBuffer`/`CreateTexture` normally allocate and bind automatically. The explicit memory path queries a creation descriptor, closer to NRI's `Get*MemoryDesc2`; do not assume NRI's resource-query or allocation signatures. |
| Descriptor sets | PipelineLayout contains set/range declarations; pools allocate sets. | `AllocateDescriptorSets` has no variable-descriptor-count argument. `UpdateDescriptorRanges` takes one set and consecutive range indices, rather than NRI's array of update records. |
| Constants and binding | Bind the pipeline layout before descriptor sets and constants. | `CmdSetConstants` uses a push-constant declaration index, data and size; it is not NRI's `CmdSetRootConstants` descriptor with offset/bind point. |
| Barriers | Explicit before/after access, stages and texture layout. | Inspect `VriBarrierGroupDesc` and its supported fields; NRI flags and numeric enum values are not interchangeable. |
| Synchronization | Fence is a monotonic timeline used by queues and the host. | Submit/idle return `VriResult`. `WaitForFence` adds a bounded host wait beside the existing infinite `Wait`. A VRI Fence is not Vulkan's binary host fence. |
| Optional features | Query device capabilities and extension tables. | The supported surface and table boundaries differ. Gate each path on the returned VRI capabilities, not the NRI feature list. |

The normal sequence remains device -> core interface -> queue/allocator -> resources/layout/pipeline ->
record barriers and commands -> submit with a timeline signal -> wait before reuse or destruction.
For descriptor updates, `baseRange` indexes the declared `ranges` array. It is **not** a shader binding number:
range index 0 can declare `baseRegister = 7`; its descriptors are updated through range index 0.
On Direct3D 12, constant buffers and storage buffers are root descriptors whose register is the range's
`baseRegister`, in the set's `registerSpace`. The other ranges form descriptor tables in which each register class
(`t` textures, structured buffers and acceleration structures; `u` storage textures; `s` samplers) is numbered from
0 in range order. A shader shared with Vulkan pins these registers with `register()` beside `[[vk::binding]]`, as
`shaders/examples/rt_gltf.slang` does.

## Coordinate conventions

`vriDefaultDeviceCreationDesc()` sets the required `structSize` and Vulkan defaults. An incorrectly sized
creation descriptor or invalid convention enum fails before backend initialization. Select a preset with
`vriGetConventionPreset()`, then override any field before creation. `vriGetCoordinateConventions()` returns a
copy of the immutable device configuration. Vulkan/Metal presets choose right-handed, column-major,
column-vector math; Direct3D chooses left-handed math. These are documented helper policies, not API mandates.

The authoring-to-rasterizer transform returned by `vriGetCoordinateTransform()` is explicit:

- Vulkan uses positive viewport height for Y-down, negative height for Y-up. Other backends retain their portable
  Y-up raster contract; the queried factor converts Y-down shader outputs when needed.
- A [-1, 1] authored clip depth is converted to [0, 1] by `z = 0.5 * z + 0.5 * w`. Authored [0, 1] is unchanged.
- Bottom-left authored UV becomes top-left through `v = 1 - v`. Upload/readback row zero always remains the top
  row; changing UV policy never changes raw texture bytes or pixel coordinates.
- `vriMakePerspectiveProjection()` produces an authored projection; `vriTransformProjection()` makes it ready
  for the queried rasterizer, preserving off-center and jitter terms for row/column storage and multiplication.
  Apply the conversion once, either in the projection or in the shader. World handedness is not converted by
  the clip correction; it is selected when constructing the projection/view data.

Raw precompiled shaders must obey their authored contract and explicitly use correction factors if needed;
VRI does not rewrite arbitrary SPIR-V, DXIL or WGSL. The Slang helpers and shader include path support the same
conversion without target-specific shader copies. ImGui always declares its own Y-up source convention.
OpenGL retains its current-native-context requirement; immutable convention queries do not activate a context.

## Resource descriptions

`CreateBuffer`, `CreateTexture`, their exportable variants and `GetBufferMemoryDesc` / `GetTextureMemoryDesc`
check the description before the backend sees it. The check is shared, so every backend refuses the same
descriptions the same way. Before 0.3.8 they differed. Every backend took a height, depth, layer, mip or sample
count of 0 as 1, and D3D12 and Metal a width or size of 0 too. GL and Metal turned a Cube of 4 layers into 6
faces. WebGPU and GL returned success and reported the error later. Vulkan left it to the validation layer.

A refused description returns `VriResult_InvalidArgument` and creates nothing (the queries return a zero
`VriMemoryDesc`). The device callback gets one error that names the field, for example
`CreateTexture: a Cube has 6 layers, not 4 (layerNum)`. Refused are:

- a buffer `size` of 0, or a `size` that is not a multiple of a non-zero `structureStride`;
- a texture `width`, `height`, `depth`, `layerNum`, `mipNum` or `sampleNum` of 0;
- a 1D or 2D texture with `layerNum` above 1 (use the array type);
- a Cube whose `layerNum` is not 6, and a CubeArray whose `layerNum` is not a multiple of 6;
- a 3D texture whose `layerNum` is not 1, any other type whose `depth` is not 1, and a 1D or 1DArray texture
  whose `height` is not 1;
- a `mipNum` above floor(log2(largest extent)) + 1, the full chain down to 1 texel;
- a depth/stencil format with `ColorAttachment` or `ShaderResourceStorage` usage, and a color format with
  `DepthStencilAttachment` usage.

Device limits, such as the largest texture dimension, are not part of this check.

On GL, a CubeArray is a `GL_TEXTURE_CUBE_MAP_ARRAY`, whose layer-face `layer * 6 + face` is the VRI layer, and
needs desktop GL 4.0 or later. GLES and WebGL refuse it with `VriResult_Unsupported`: WebGL 2 has no cube map
arrays, and GLES 3.2 has them, but VRI's ES shaders are ESSL 300, which cannot sample one. Before 0.3.8, GL
created a single cube for any CubeArray. The texture type picks the GL target, so a 2DArray of one layer is a
`GL_TEXTURE_2D_ARRAY`. Before 0.3.8 it was a plain 2D texture, which a `sampler2DArray` cannot sample.
1D and 1DArray textures are `VriResult_Unsupported` on GL, GLES and WebGL, and `texture1DMaxDim` is 0 there.
GLES and WebGL have no 1D textures, and desktop GL's are not wired; use a 2D texture 1 texel high. GL's
`CreateTexture` and `CreateBuffer` also read `glGetError` after
creating the object. On an error they delete it and return `VriResult_OutOfMemory` for `GL_OUT_OF_MEMORY`, as
the other backends return on an allocation failure, and `VriResult_Failure` for any other error. The error
reported names the GL error, for example `CreateTexture: GL_INVALID_VALUE (0x0501) creating the texture`.
Errors that earlier calls left in the context are cleared first, so they are not taken for the creation's.

GL attaches one layer of a texture as a render target, resolve target, copy end or readback source: a layer of a
2D array, cube map array or 3D texture, or a cube face. Before 0.3.8, it attached every texture with its own
target, which an array, a cube map array or a cube is not, and its DSA path attached layer 0 whatever the view
said.

`CmdCopyTexture` follows its region on every backend. The source region sets the offset, the size, the mip and
the layers; the destination region gives its own offset, mip and base layer. A zero width, height or depth is the
source mip's full extent, a zero layerNum is one layer, and no region at all is the whole of mip 0, layer 0. Before
0.3.9, GL copied mip 0 of one layer at the source's full size whatever the region said. D3D12 took a zero height
or depth as 1, and Metal took a zero size at a mip above 0 as the size of mip 0 and copied one layer. Vulkan copied
a depth texture with no region as color.

On desktop GL 4.3+ a copy is one `glCopyImageSubData`, for every format. Without it (GLES, WebGL and desktop GL
4.1), GL copies with one framebuffer blit per layer or slice at the same size, with `GL_NEAREST`, through the
depth or depth-stencil attachment for those formats. These copies are refused with an error instead:

- a block-compressed texture;
- a multisample texture (a blit into a multisample framebuffer is invalid, and one out of it is a resolve);
- a format the context cannot attach to a framebuffer, which `glCheckFramebufferStatus` reports.

A copy within one texture works on every backend when the source and destination are different subresources:
a different mip, or layer ranges that do not intersect. One mip of a 3D texture, all its slices, is one
subresource. When they share a subresource, `CmdCopyTexture` reports an error and copies nothing, whether or not
the regions overlap. The rule is the one every API allows:

- D3D12's `CopyTextureRegion` takes different subresources of one resource only.
- WebGPU's `copyTextureToTexture` requires the two sets of subresources to be disjoint.
- On GLES and WebGL, a blit between identical buffers is an `INVALID_OPERATION`. ES 3.0 §4.3.3 says different
  mipmap levels, layers and cube faces of a texture are not identical buffers, so the blit path copies between
  them.
- Vulkan allows a shared subresource only in the `GENERAL` layout, which VRI's copy does not use.

Desktop GL and Metal would allow non-overlapping regions of one subresource, but VRI refuses them there too, so
the rule is the same on every backend.

`CmdReadbackTextureToBuffer` reads a depth-only texture through its depth attachment on desktop GL. GLES and
WebGL refuse depth readback with an error, because their `glReadPixels` reads no depth, and GL reads back no packed
depth-stencil format.

Known limitation: WebGPU validates a texture or buffer itself, and when that validation fails, `CreateTexture` /
`CreateBuffer` still return `VriResult_Success`. WebGPU hands back an error object rather than nothing, and its
error arrives later, through the device's uncaptured-error callback, in the log. The descriptions listed above
never reach WebGPU. What remains is mainly a description beyond the device's limits.

Known limitation: multisample 2DArray textures. GL refuses them with `VriResult_Unsupported`: desktop GL has
`GL_TEXTURE_2D_MULTISAMPLE_ARRAY`, but this backend has neither that target nor per-layer attachments, and
GLES and WebGL multisample through renderbuffers, which cannot be arrays. Before 0.3.8, GL created a single
multisample 2D texture and dropped the layers. WebGPU allows a multisample texture of one layer only. It
reports a larger one itself, after `CreateTexture` has returned success (see above). Metal creates a
multisample 2DArray of any layer count. Before 0.3.8, one of a single layer got the plain array type. That fix is
compiled in CI but has not run: no CI runner has a Metal device.

## Submission, completion and descriptors

`QueueSubmit`, `QueueWaitIdle` and `DeviceWaitIdle` return `VriResult`; check the result before reusing resources.
`WaitForFence(fence, value, timeoutNanoseconds)` polls when the timeout is zero and waits indefinitely for
`UINT64_MAX`. `VriResult_Timeout` leaves the completed value unchanged. `Wait()` remains the infinite-wait
convenience entry and reports errors through the device callback. A successful submit accepts work; it does
not establish completion. Keep command storage, descriptors, resources and signaled fences alive until their
last GPU use has completed. The one exception is a fence on the WebGPU and GL backends, where a browser host
cannot wait for the GPU: it may be destroyed while a submission that signals it is still in flight. Vulkan,
D3D12 and Metal keep the rule. Host waits, object destruction and new submissions must follow the
[threading contract](docs/threading.md).

Vulkan/D3D12/Metal use native timeline primitives. GL tracks `GLsync` objects instead of publishing requested
values at submission. It still records immediately on the current context; submission waits cannot reorder
commands already recorded. WebGPU publishes completed values from queue completion callbacks, in submission
order. Its logical queue types share one native queue, as GL's do, so submission order already places a
submission after the earlier ones that signal its wait fences and `QueueSubmit` does not wait on the host.
WebGL/WebGPU host waits (`Wait`, `WaitForFence`) yield to the browser through Emscripten Asyncify; in a program
linked without it, an unbounded wait reports an error and a bounded one returns `VriResult_Timeout`.
`MapBufferAsync` reads a browser WebGPU buffer back without a wait: the browser maps it once the work already
submitted that uses it has finished, and the callback runs from the event loop. Destroying the buffer before
then cancels the map: the callback runs once, inside `DestroyBuffer`, with `VriResult_Failure`, and nothing
more arrives from the browser. `UnmapBuffer` before then aborts the map, and the callback runs inside it with
`VriResult_Failure`. Every other backend maps on the calling thread and calls back before returning, so wait
for the work (a fence) first, as for `MapBuffer`.

Known issue, browser WebGPU: destroying a device while a submission that signals a fence is still in flight frees
the record that submission's completion callback writes. In the browser the device's destruction yields to the event
loop once and does not wait for those callbacks (desktop WebGPU waits for them). VRI 0.3.15 behaves the same. This
was found by reading the code; whether the browser still calls the callback after the device is released has not
been checked. Until it is fixed, wait for the last signaling submission's fence before destroying a browser WebGPU
device.

`Present(swapChain, waitFence, waitValue)` waits on the GPU for `waitFence` to reach `waitValue`, so a frame
can be submitted and presented without a host wait. Vulkan submits that wait on the present queue, signalling
a binary semaphore per swapchain image that `vkQueuePresentKHR` waits on. Metal encodes the wait in the
command buffer that presents. D3D12, GL and WebGPU ignore the fence. D3D12 presents after the work already
submitted to the swapchain's queue, but not after work on another queue. GL and WebGPU have one queue and
present after everything submitted before. On Vulkan, a present without a fence does not wait at all.
`CreateSwapChain` returns `VriResult_Unsupported`, creates nothing and logs no error for a format the backend
cannot present, so a caller can try formats in turn; no backend substitutes another format. Vulkan and WebGPU
take the formats the surface lists. D3D12 takes the flip-model formats (RGBA8, BGRA8, RGB10A2, RGBA16F and the
sRGB 8-bit ones). GL takes RGBA8, RGBA8 sRGB and BGRA8, which its 8-bit window framebuffer holds; it has no
BGRA sRGB format. Metal takes the `CAMetalLayer` formats BGRA8, BGRA8 sRGB, RGB10A2 and RGBA16F.

A Vulkan swapchain takes its composite alpha, image usage and size from what the surface reports. Alpha is opaque
where the surface supports it. Otherwise it is inherit, then pre-multiplied, then post-multiplied, and
`CreateSwapChain` fails with an error if the surface supports none. Android emulator surfaces support only
inherit, so there the window system decides what the backbuffer's alpha means; write alpha = 1 to keep the window
opaque on every platform. Swapchain textures are color attachments everywhere, and transfer sources and
destinations only where the surface supports that. A surface without one of them logs a warning naming the missing
usage, and copies in that direction are invalid on its textures. A surface that leaves the size to the swapchain gets the requested size clamped to its
limits.

Rendering into an sRGB texture stores display-encoded bytes on every backend; desktop GL enables
`GL_FRAMEBUFFER_SRGB` for that, as GLES and WebGL always encode. This is a behavior change in 0.3.6: before it,
desktop GL stored the linear value unencoded (a clear to linear 0.2158605 read back as 55, not 128). Copies,
readback and Present move bytes through a framebuffer with `GL_FRAMEBUFFER_SRGB` off, so they keep every byte. An
MSAA resolve is not a copy: it averages the samples, and for an sRGB target it does so in linear space on every
backend (a pixel half covered by white over black resolves to 188, not 128). GL presents an sRGB swapchain
through a draw that encodes the backbuffer's linear color into the window framebuffer, because a blit would decode
it and write the linear value. A UNORM swapchain is still blitted.

The swapchain tests check API results and read back backbuffers; none reads what reaches the screen. Screen output
is measured by hand: clear an 8-bit sRGB swapchain to linear 0.2158605 (sRGB 128) and an 8-bit UNORM one to
128/255, present, capture the screen (`adb exec-out screencap` on Android, `PrintWindow` with
`PW_RENDERFULLCONTENT` on Windows) and read pixels away from any UI. Both must read 128.

`Resize` and `DestroySwapChain` may follow a `Present` at once. A present runs on the queue after the frame's own
work, so the frame's fence does not cover it; the backend waits for the present queue (Vulkan, D3D12) or relies on
the API keeping images alive until the GPU is done (WebGPU, GL, Metal).

`GetSwapChainTextureModel` says how long a swapchain's textures stay valid:

- **`VriSwapChainTextureModel_Fixed`** (Vulkan, D3D12, GL, Metal): the textures from `GetSwapChainTextures`
  stay the same until `Resize` or `DestroySwapChain`. `AcquireNextTexture` only picks one by index, so views made
  once can be used every frame. Metal returns one texture: frames are rendered into it, and `Present` copies it
  onto the layer's drawable.
- **`VriSwapChainTextureModel_Replaced`** (WebGPU): `GetSwapChainTextures` returns one handle, and each
  `AcquireNextTexture` puts the surface's new texture behind it. `Present` releases that texture and leaves the
  handle empty. This is true natively and in the browser, where `Present` only releases the texture and the
  canvas is shown when the frame's callback returns. A view made from the handle is valid only until that
  `Present`, so make views after each acquire and destroy them after the present.

Before this query, a caller could not tell the models apart: both return one texture on some backends.

Known swapchain limitations:

- D3D12 `Present` ignores `waitFence`. It is ordered after the work already submitted to the swapchain's
  queue, but not after work submitted to another queue; make that queue's work a dependency of a submission
  on the swapchain's queue first.
- Vulkan `AcquireNextTexture` waits on the host until the image is available and ignores `acquireFence` and
  `signalValue`: it never signals that fence, so do not make a submission wait on it.
- There is no query for the usages a swapchain's textures actually have. On a Vulkan surface that does not
  support transfer usages, the only sign is a warning from `CreateSwapChain` and `Resize`. A query for swapchain
  texture usages may be added later.
- On Windows with NVIDIA's Vulkan driver (seen with 621.01), destroying a Vulkan swapchain that has never
  presented ends the process if the D3D12 debug layer is on in it: the driver presents through D3D12, and the
  layer reports one of the driver's own resources as released while in use (`CORRUPTION`). A D3D12 device created
  with `enableValidation` turns that layer on for the whole process, and it cannot be turned off again. Native
  WebGPU is affected too where it runs on Vulkan. Present at least once before destroying a swapchain (`Resize`
  destroys the previous one), or keep code that enables D3D12 validation in a separate process.

`UpdateDescriptorRanges` preserves previously written ranges. Declaration order and shader binding numbers
are independent. GL and WebGPU support one descriptor per range; unsupported descriptor arrays fail during
layout creation instead of silently binding only the first element. WebGPU also rejects partially-bound and
variable-sized ranges because its bind-group layout does not express those contracts. A WebGPU set must have
all required ranges initialized before binding. GL descriptor pools own their allocated CPU sets and release
them on reset or destruction.

## Backend details

**✅ Native** &nbsp;·&nbsp; **🟡 Emulated / Simulated** &nbsp;·&nbsp; **⬜ Planned** (the API supports it; not yet in VRI) &nbsp;·&nbsp; **❌ Unsupported by the API**

- **Planned (⬜).** A few cells are things the backend's API *can* do but VRI hasn't wired yet —
  distinct from ❌ (the API genuinely can't). Currently: **Metal** subgroup / wave operations
  (SIMD-group functions) and fragment-shader barycentrics (`[[barycentric_coord]]`) — these await
  Apple hardware to implement and verify.
- **Push constants** are one call, `CmdSetConstants`, on every backend, but each backend passes them its own way
  and has its own size limit. VRI enforces only WebGPU's. With validation on (`enableValidation`),
  `CreatePipelineLayout` warns on every backend about a block larger than 64 bytes, which WebGPU refuses, and
  still creates the layout. Per backend:
  - Vulkan: push constants, up to the device's `maxPushConstantsSize`; the specification requires at least 128
    bytes, and 256 on Vulkan 1.4 (the Required Limits table in Vulkan-Docs `chapters/limits.adoc`).
  - Direct3D 12: root constants. A root signature holds at most 64 DWORDs, and each constant costs one, shared with
    the layout's other root parameters ([Root signature limits](https://learn.microsoft.com/en-us/windows/win32/direct3d12/root-signature-limits)).
  - Metal: `setBytes` on the encoder.
  - OpenGL, OpenGL ES and WebGL 2 have no push constants: VRI sets ordinary uniforms (🟡), within the context's
    uniform limits.
  - WebGPU: immediate data, set with `SetImmediates`. Slang declares the block as `var<immediate>` under
    `requires immediate_address_space;`. Immediate data holds at most `maxImmediateSize` bytes, 64 in Dawn, and only
    scalars, vectors and structures of them: no matrices and no arrays (Slang lowers a matrix to an array). Split a
    matrix into vectors, as the shadow-mapping and stencil-outline examples do, or move it to a constant buffer, as
    the queries example does. `CreateGraphicsPipeline` and `CreateComputePipeline` return `VriResult_Unsupported`,
    and report the reason as an error message, for a block larger than `maxImmediateSize`, for a block holding a
    matrix or an array, and when the WebGPU implementation lacks the WGSL language feature
    `immediate_address_space`. WebGPU itself would report these only later, in the log. The device is still created
    without that feature; only pipelines with push constants are refused. Chrome's release notes list the feature
    for Chrome 149–150 ([New in WebGPU 149–150](https://developer.chrome.com/blog/new-in-webgpu-149-150)); no
    browser was tested for it. WebGPU clears immediate data when a pass begins, so every pass VRI begins sets the
    last block `CmdSetConstants` gave again. Each recording starts with no block, and bytes a recording has not set
    are zero. A draw or dispatch before any `CmdSetConstants` in its recording is a WebGPU validation error, and the
    command buffer does not execute (Dawn `src/dawn/native/CommandBufferStateTracker.cpp` at `dfc836b2`: "Required
    immediate data at offset … was not set"); on the other backends the values are undefined.
- **Bindless** is exposed uniformly: where the backend lacks the hardware feature, VRI provides a transparent
  fallback (a texture-array path) that produces the same result.
- **Ray tracing** is hardware-accelerated on Vulkan & Direct3D 12 (ray query *and* a full
  raygen/miss/hit pipeline, plus **acceleration-structure compaction** to shrink a built BLAS/TLAS
  to its exact size) and on Metal (inline ray query). On **WebGPU and OpenGL** — which have
  compute but no ray-tracing hardware — VRI traces rays in a **compute shader** instead (🟡). Where
  there's no compute at all (WebGL 2 / OpenGL ES), ray tracing is unavailable.
- **Bindless on Metal** is implemented but currently unverified (no Apple hardware in CI).
- **Desktop WebGPU** runs on [Dawn](https://dawn.googlesource.com/dawn), which webgpu-sdk v0.2.1 builds from
  source into one static library; the browser's WebGPU is reached through Emscripten's emdawnwebgpu, the same Dawn
  generation. VRI asks Dawn for an adapter on Direct3D 12 and then Vulkan on Windows, on Vulkan on Linux and on
  Metal on macOS, and never lets Dawn choose: webgpu-sdk's Dawn has no Direct3D 11 or OpenGL backend. On a machine
  with none of these APIs, `vriCreateDevice` for WebGPU fails with the error "no WebGPU adapter (desktop WebGPU
  runs on Direct3D 12 or Vulkan on Windows, Vulkan on Linux, Metal on macOS)".
  - On Windows, Dawn's Vulkan is only the fallback for when the Direct3D 12 adapter request fails; VRI has no
    setting to choose it. The tests do not normally reach it and CI does not cover it. It was run once in full, on
    one machine (NVIDIA GeForce RTX 4090 Laptop GPU, driver 621.24), with the request order changed locally to
    Vulkan first: 228 of 231 test cases passed. The 3 failures were the steady-state allocation tests on WebGPU,
    which now skip WebGPU. Dawn's Vulkan backend itself is covered by Linux CI, where WebGPU runs on Vulkan over
    Mesa's lavapipe (llvmpipe).
  - On Direct3D 12, Dawn compiles shaders with the system FXC (`d3dcompiler_47.dll`); WebGPU features that need
    DXC are unavailable there.
  - The Dawn library is built for the static CRT only, so on Windows the WebGPU backend cannot be configured with
    `--runtimes=MD` or `MDd`; configuring fails with the reason.
  - Once the Direct3D 12 debug layer is on in a process (a VRI Direct3D 12 device created with `enableValidation`
    turns it on for the whole process), a WebGPU device on Direct3D 12 treats any error the debug layer reports as
    the loss of the device. One such error is known: the first MSAA resolve into a new texture reports message 1422
    (a placed render target used before a Discard, Clear or Copy). The cause is in Dawn: its Direct3D 12 backend
    initializes a resolve target only for a partial resolve (`EnsureResolveTargetInitialized` in
    `src/dawn/native/d3d12/CommandBufferD3D12.cpp`), and a program that uses Dawn alone, without VRI, reproduces it.
    On Windows the tests therefore run in two processes, one without the WebGPU backend and one without Direct3D 12.
  - Before Dawn, desktop WebGPU ran on wgpu-native (webgpu-sdk v0.1.3 and earlier), which wrote GPU timestamps at
    any point of a command buffer; see the timestamp queries below.
- **Web builds use WebAssembly exception handling** (`-fwasm-exceptions`) since 0.3.15, instead of Emscripten's
  JavaScript-based exceptions. SPIRV-Cross reports a SPIR-V module it cannot translate for WebGL 2 by throwing,
  and the GL backend catches that so pipeline creation fails with an error rather than ending the program. One
  program cannot mix the two kinds of exception handling, and the static Slang compiler libraries use
  WebAssembly's. Programs that link VRI need `-fwasm-exceptions` at link time and a browser with WebAssembly
  exception handling. A program linked with `-sASYNCIFY` must not wait or yield from inside a `catch` block: no
  fence or queue wait, `MapBuffer` on a readback buffer, `vriCreateDevice` for WebGPU or `emscripten_sleep` there.
  [Binaryen's Asyncify](https://github.com/WebAssembly/binaryen/blob/version_133/src/passes/Asyncify.cpp) supports
  WebAssembly exceptions except an unwind from within a catch block. Pausing inside a `try` block works. VRI's own
  catch only reports the error and returns.
- **External memory / interop** exports OS handles (Win32 / fd) for a buffer/texture's backing
  memory and for timeline fences (`ext/vri_ext_external.h`), so a **CUDA** kernel — or OptiX,
  NVENC, another process, or another graphics API — can import the same memory and timeline.
  VRI itself does **not** depend on CUDA; it only produces the handles the consumer imports.
  Implemented on **Vulkan** (`VK_KHR_external_memory/semaphore`) and **Direct3D 12** (shared
  committed resources + shared fences); the opt-in `example-cuda-interop` runs on both
  (`VRI_API=vulkan|d3d12`).
- **Native-handle interop** (`ext/vri_ext_interop.h`, `VRI_INTERFACE_INTEROP`) is the **OpenXR**
  seam: it hands out VRI's native objects (`GetDeviceNativeHandles` → `VkInstance`/`VkPhysicalDevice`/
  `VkDevice`/queue) to build an `XrGraphicsBindingVulkanKHR`, and wraps externally-created textures
  (`WrapTexture`, e.g. OpenXR swapchain `VkImage`s) back into `VriTexture`. For `XR_KHR_vulkan_enable2`,
  `VriDeviceCreationDesc::nativeCreateInfo` (a `VriVulkanCreateHooks`) lets OpenXR interpose
  `vkCreate{Instance,Device}` while VRI still builds the create-infos. VRI does **not** depend on
  OpenXR — the opt-in `example-openxr` (`--vri_build_openxr=y`) links the loader and renders both eyes
  in one multiview pass; verified rendering on the Meta XR Simulator. Needs an OpenXR runtime to run,
  so it is never built in CI.
  **Metal** implements the same interface for `XR_KHR_metal_enable`: `GetDeviceNativeHandles` returns
  the `id<MTLDevice>` and the `id<MTLCommandQueue>` that an `XrGraphicsBindingMetalKHR` takes, and
  `WrapTexture` wraps an OpenXR swapchain `id<MTLTexture>` (2D, or a 2D array whose length matches
  `layerNum`). `nativeCreateInfo` may point at a `VriMetalCreateInfo` holding the device that
  `xrGetMetalGraphicsRequirementsKHR` returns; without one the backend uses the system default device.
- **GPU timestamp queries** (`ext/vri_ext_query.h`) record the GPU clock at points in a command
  buffer and resolve the ticks into a buffer; scale by `VriDeviceDesc::timestampPeriodNanoseconds`
  for nanoseconds. The basis of a GPU profiler — see `example-profiler`. On **Vulkan**, **Direct3D
  12**, **Metal** (an `MTLCounterSampleBuffer`; Apple GPUs sample only at encoder stage boundaries,
  so each timestamp opens a one-shot blit encoder, and the counter buffer is resolved CPU-side in the
  submit's completion handler), and **desktop OpenGL 4.4+** (`glQueryCounter` + a query buffer object;
  GLES/WebGL have no core timer query). **WebGPU** has none, on the desktop or in the browser: WebGPU writes
  timestamps only inside passes, and Dawn writes them elsewhere in an encoder only with its `allow_unsafe_apis`
  toggle, which VRI leaves off. Desktop WebGPU had them on wgpu-native, so moving it to Dawn removed them. **Occlusion queries** (samples-passed) are also supported on Vulkan + D3D12 +
  Metal (a native visibility-result buffer + `MTLVisibilityResultModeCounting`) + desktop OpenGL
  (WebGPU's occlusion binds the query set at pass-begin, which this API doesn't express),
  **pipeline-statistics queries** (per-stage invocation counts, a portable `VriPipelineStatistics`
  struct) on Vulkan + D3D12 + desktop OpenGL 4.6 (via `ARB_pipeline_statistics_query`, one GL query
  object per stat; Apple GPUs expose no statistic counter set), and **calibrated timestamps** (a
  correlated GPU+CPU clock pair, for aligning GPU spans with a CPU trace) on Vulkan + D3D12 + Metal
  (`[MTLDevice sampleTimestamps:gpuTimestamp:]`).
- **Multiview** (single-pass layered rendering) renders to several layers of an array target in one
  pass, selected by a `viewMask` on both the graphics pipeline (`VriOutputMergerDesc::viewMask`) and
  the render pass (`VriAttachmentsDesc::viewMask`); the shader reads the per-view index via
  `SV_ViewID` (→ SPIR-V `gl_ViewIndex` / `gl_ViewID_OVR`). This is the basis of single-pass VR stereo.
  Implemented on **Vulkan** (core 1.1 multiview), **Direct3D 12** (`ViewInstancing` — one draw fans
  out to N view instances, each routed to its own render-target array slice via the pipeline's
  per-view `RenderTargetArrayIndex`; the shader reads `SV_ViewID`), **Metal** (SPIRV-Cross emits the
  instanced form — the draw's instance count is multiplied by the view count and each view writes its
  array slice via `[[render_target_array_index]]`), and **OpenGL / OpenGL ES** (`GL_OVR_multiview2`,
  the standalone-headset path; SPIRV-Cross emits the `gl_ViewID_OVR` form). Exposed via
  `VriDeviceDesc::hasMultiview` + `maxViewCount`.
- **Built-in Dear ImGui renderer** (`ext/vri_ext_imgui.h`, `VRI_INTERFACE_IMGUI`) draws ImGui
  through VRI's own core interface, so a single renderer covers every backend with no per-backend
  `imgui_impl_*` and it flows through the validation layer for free. VRI does **not** depend on or
  link Dear ImGui: the application owns the ImGui environment (context, input, `NewFrame`) and each
  frame hands VRI a backend-neutral, flattened `VriImguiDrawData` (so no ImGui types cross into
  VRI). Each draw command carries the texture it samples (`VriImguiDrawCommand::textureView`), so
  user images and **ImGui 1.92's dynamic, host-owned textures** work, not just the font atlas — the
  host creates textures with the core interface, routes them through ImGui's texture id, and tells
  the renderer to drop a cached binding (`FreeImguiTexture`) when a texture is destroyed.
  **Docking + multi-viewport** are supported: each detached OS window ImGui spawns gets its own
  `VriImguiViewport` (independent geometry buffers, sharing the pipeline/font/texture cache) driven
  by the `*To` calls, so several windows render per frame without clobbering each other. The examples
  enable docking and multi-viewport (detached OS windows) by default — drag a panel out of the main
  window to pop it into its own OS window; opt out with `VRI_IMGUI_VIEWPORTS=0` (auto-off in headless
  capture). The examples' control panel is drawn with it.
- **Pipeline cache** (`ext/vri_ext_pipeline_cache.h`, `VRI_INTERFACE_PIPELINE_CACHE`) lets the
  driver reuse work (shader compilation, PSO assembly) across pipeline creations and across runs:
  pass a cache in `VriGraphicsPipelineDesc::pipelineCache`, serialize it on exit
  (`GetPipelineCacheData`), and seed the next launch (`CreatePipelineCache`) for fast warm startup.
  A stale or foreign blob is detected and ignored, so seeding is always safe. On **Vulkan**
  (`VkPipelineCache`), **Direct3D 12** (`ID3D12PipelineLibrary`, keyed by a stable hash of each
  pipeline's definition), **Metal** (an `MTLBinaryArchive` populated at pipeline creation; the blob
  is bridged through a temp file since Metal only serializes to a file URL), and **desktop OpenGL**
  (emulated with program binaries — a cache hit restores the linked program via `glProgramBinary`,
  skipping the GLSL compile + link). WebGPU and WebGL 2 expose no cache blob (their runtime caches
  shaders internally), so they report `Unsupported`.
- **GPU-driven draw count.** `CmdDrawIndirectCount` / `CmdDrawIndexedIndirectCount` take the *number*
  of draws from a GPU buffer (a `uint32` at an offset, clamped to `maxDrawNum`) instead of the CPU —
  so a compute pass can decide how many draws to issue. Gated by `VriDeviceDesc::hasDrawIndirectCount`.
  On **Vulkan** (`vkCmdDraw*IndirectCount`), **Direct3D 12** (`ExecuteIndirect` with a count buffer,
  command signature cached by stride), and **desktop OpenGL 4.6** (`glMultiDraw*IndirectCount`).
  (Plain `CmdDrawIndirect` / `CmdDrawIndexedIndirect`, with a CPU-known count, are separate and more
  widely supported.)
- **Live VRAM budget.** `GetVideoMemoryInfo(device, location, &info)` reports the OS-current memory
  budget and current usage (bytes) for a memory location, for streaming / eviction decisions. On
  **Vulkan** (`VK_EXT_memory_budget`), **Direct3D 12** (`IDXGIAdapter3::QueryVideoMemoryInfo`), and
  **Metal** (working-set size); **OpenGL** and **WebGPU** have no portable query, so they return
  `Unsupported`.
- **Clear storage buffer.** `CmdClearStorageBuffer(cmd, buffer, offset, size, value)` fills a storage
  buffer region with a repeated `uint32` outside a render pass — e.g. resetting an atomic counter or
  accumulation buffer before a compute pass. Gated by `VriDeviceDesc::hasClearStorageBuffer`. On
  **Vulkan** (`vkCmdFillBuffer`), **Direct3D 12** (`ClearUnorderedAccessView` via a transient UAV),
  and **desktop OpenGL 4.3** (`glClearBufferSubData`); WebGPU/Metal (no arbitrary-value buffer fill)
  report `Unsupported`. **`CmdClearStorageTexture`** clears a storage texture to a color the same way
  (`vkCmdClearColorImage` / `ClearUnorderedAccessView{Float,Uint}` / `glClearTexImage`, GL 4.4),
  gated by `hasClearStorageTexture`.

## API migration scope

VRI retains one NRI-style API. [PR #23](https://github.com/zzxzzk115/VRI/pull/23) adds the optional
cooperative-vector interface without changing the existing coordinate contract.
[PR #24](https://github.com/zzxzzk115/VRI/pull/24) introduces device-owned conventions and development version
**0.2.0**; [PR #25](https://github.com/zzxzzk115/VRI/pull/25) fixes descriptor and completion semantics.
The Vulkan-style vocabulary rewrite and alternative dual-interface proposal are cancelled. These changes are
an open review stack, not a release announcement.

## Cluster acceleration structures

Vulkan devices with [VK_NV_cluster_acceleration_structure](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cluster_acceleration_structure.html)
and D3D12 devices with [NVAPI cluster operations](https://docs.nvidia.com/nvapi/group__dx.html)
can build a batch of triangle clusters (CLAS) on the GPU and group them into one or more bottom-level
acceleration structures. The resulting addresses fit the usual TLAS instance records. A CLAS address
itself cannot be used as the instance reference.

On Windows x64, configure with `xmake f --vri_backend_d3d12=y --vri_d3d12_nvapi=y` to link the
optional NVIDIA SDK. The default build has no NVAPI dependency. A driver capability query gates
the interface for the selected device. Both direct builds and templates support DXR inline queries.

For D3D12 use tightly packed input records, with `VriClusterBottomLevelRecord::addressStride` set
to zero (reserved in NVAPI, always eight-byte references). Vulkan uses eight for packed references.
Use device memory for storage, scratch and GPU-written buffers, including instance records. Stage
initial instance data with a copy. Keep input records and output UAVs in separate resources within
each command. Give address outputs consumed by another build both `StorageBuffer` and
`AccelerationBuildInput` usage so VRI transitions them to non-pixel shader reads. For addresses
embedded in records, the caller supplies readable vertex, index and bounds data. AS storage
remains in the DXR acceleration structure state.

Request `VriFeature_ClusterAccelerationStructure` with `VriFeature_RayQuery`, `VriFeature_RayTracing`
or both. With `bestEffort`, check the traversal flag as well as `hasClusterAccelerationStructure`.
If only traversal was granted, use the usual triangle BLAS path. A required cluster request fails
with `VriResult_Unsupported` when either the extension or the traversal prerequisite is missing.

1. Query `VRI_INTERFACE_CLUSTER_ACCELERATION_STRUCTURE` and read `GetClusterProperties` for device limits
   and byte alignments. Use `GetClusterBuildSizes` twice, once for triangles and once for bottom levels.
   Allocate storage for each and size shared scratch to the larger requirement.
2. Supply one `VriTriangleClusterRecord` per cluster. Each record points to float3 positions and
   local indices. Set the packed word with `vriClusterCountsAndFormats`. Keep a mapping from cluster
   ID and local triangle index to the original mesh when the shader needs global primitive identity.
3. Record `CmdBuildClusterAccelerationStructures` for triangles. Point each `VriClusterBottomLevelRecord`
   at a list of unique addresses from this output, then record the bottom-level batch. Both calls accept
   an optional GPU count and return addresses in record order. Create both record arrays and any count
   buffer with `VriBufferUsage_AccelerationBuildInput`. Synchronize GPU producers with
   `VriAccess_IndirectBufferRead` at `VriPipelineStage_AccelerationStructureBuild`. The caller guarantees the contents of
   GPU records, bounds on aggregate counts and non-overlapping live allocations.
4. Write bottom-level addresses directly into the instance buffer by setting the output region to
   the first instance's reference field and the stride to the instance size. The instance buffer needs
   both `StorageBuffer` and `AccelerationBuildInput`. Build the TLAS normally. Keep the CLAS and
   bottom-level storage alive while the TLAS is in use. No CPU address readback is needed.

For deforming meshes, replace the direct triangle build with two operations. Size each separately
using the triangle limits, including aggregate vertex and triangle counts.

1. Build `TriangleTemplate` once from `VriTriangleClusterTemplateRecord` entries. Use `templateAlignment`
   for storage. Reference positions are optional. Omit the bounds address unless the box encloses
   every pose. Write the resulting addresses directly into the `templateAddress` fields of a strided
   `VriTriangleClusterInstanceRecord` array with both storage and build input usage.
2. For each pose, use `InstantiateTriangle` with the new float3 positions and a byte stride of 12 for
   packed data. D3D12 always requires positions at instantiation. NVAPI only uses reference positions
   to optimize template creation. Vulkan permits a zero address when the template contains positions.
   Use `clusterAlignment` for the resulting CLAS. The template must remain live until
   instantiation finishes. Assemble the bottom level from the instantiated addresses as in step 3.
   Wait for any earlier traversal before overwriting live CLAS or bottom-level storage.

The interface covers implicit destinations and one geometry index per cluster. Mesh partitioning
is application-owned. See [the two-cluster fixture](tests/cluster_scene.h) for both paths.

## Cooperative-vector shader inference

`VriFeature_CooperativeVector` enables the optional `VRI_INTERFACE_COOPERATIVE_VECTOR` table and
`VriDeviceDesc::hasCooperativeVector`. First implementation: Vulkan; other backends do not provide the table.
A required request (`bestEffort = false`) fails with `Unsupported` if unavailable. A best-effort request may
create a device with the flag unset. This is not a general ML runtime and does not silently replace inference
with scalar arithmetic.

- `GetCooperativeVectorDeviceProperties()` reports supported shader stages and maximum vector length.
- `GetCooperativeVectorProperties()` enumerates complete input/interpretation/matrix/bias/result type tuples.
  Query the count, allocate the array, then read it. Independently supported scalar types cannot be freely combined.
- `ConvertCooperativeVectorMatrix()` takes `VriConvertCooperativeVectorMatrixInfo`: borrowed host addresses,
  byte capacities, component types, matrix dimensions, layouts and strides. A null destination queries its size.
  Short source/destination buffers and overlapping ranges fail before conversion writes. Same-type layout conversion,
  Float32/Float16 conversion and Float32/Float16 to/from supported Float8 are implemented.

The inference-optimal representation is device/driver-specific. Store portable weights and convert on load;
use the normal VRI buffer upload path afterward. Matrix offsets passed to Slang must satisfy its alignment rules;
the test packs each matrix/bias at a 64-byte boundary. Shaders own network shape and activation functions.
Training, GPU matrix conversion and inference on D3D12/Metal/WebGPU/GL are not implemented. Availability of a
ray/mesh stage here does not enable that separate stage feature.

The Vulkan shader baseline enables queried cooperative vectors, replicated composites and Vulkan memory model,
which the pinned Slang CoopVec lowering requires. Available Float16/Int8 arithmetic is enabled too; component-type
extensions are enabled when advertised. All feature checks and native conversions stay inside VRI.
See [Khronos cooperative vectors](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_vector.html),
[host matrix conversion](https://docs.vulkan.org/refpages/latest/refpages/source/vkConvertCooperativeVectorMatrixNV.html)
and [Slang CoopVec](https://docs.shader-slang.org/en/stable/external/core-module-reference/types/coopvec-04/index.html).

```sh
xmake f -m release --vri_build_examples=n --vri_build_tests=y --vri_build_tools=y
xmake build vri-tests vri-shaderc
xmake run vri-tests --test-case='cooperative vector:*'

# Regenerate only this test shader, with the required capability explicit.
build/linux/x86_64/release/vri-shaderc shaders/tests/neural_inference.slang \
    -o shaders/tests/neural_inference_spv.h --var g_neuralInferenceSpv \
    --target spirv --capability spvCooperativeVectorNV
```

The offline test evaluates 65 inputs through an 8 → 16 → 4 FP16 MLP with ReLU, compares every output against
independent CPU arithmetic, checks opt-in/unsupported behavior, count queries, conversion bounds and exact
Float16/Float8 weight round trips. Both raw and validation-wrapped devices run the same test. Linux RTX 4060
Laptop maximum MLP error: 0.000122070 (limit 0.002). This is not acceptance on other devices or backends.

The `example-mlp` image demo uses a trained 2 -> 32 -> 32 -> 3 ReLU network. Its FP32 portable weights
are converted once to FP16/device-optimal matrices and FP16 biases, then uploaded through ordinary VRI buffers.
The default SDL3/ImGui window compares reference/prediction/error, with live error amplification and preview zoom.
`--offline` runs the same compute/verification path without initializing SDL video or ImGui; automated example runs
select it explicitly. No external model file, Python environment or inference SDK is needed for either mode.
GPU resources are reused; command recording stays before the display pass, and the GUI cache is released only
after GPU completion and before destroying its texture view. Both modes verify and export the three panels.

On the tested RTX 4060 Laptop, 256x256 inference has maximum CPU-reference error 0.0023849 (limit 0.01),
analytic-fit RMSE 0.0130625 (limit 0.03), and at most one UNORM byte of image error. The 137x137 case also passes.
These are correctness checks, not inference performance measurements. OpenGL reports unsupported (exit 77);
`xmake examples` counts such skips separately and still fails on diagnostics or other nonzero exit codes.

The original procedural target, deterministic training seed, Adam implementation and generated weights are in
`examples/mlp/`. Retraining is optional and requires NumPy; use the normal formatter after generation:

```sh
python examples/mlp/train.py
clang-format -i examples/mlp/model_weights.h
build/linux/x86_64/release/vri-shaderc shaders/examples/mlp_image.slang \
    -o shaders/examples/mlp_image_spv.h --var g_mlpImageSpv \
    --target spirv --capability spvCooperativeVectorNV
```

`VriCooperativeVectorProperties::transpose` advertises *additional* support for transposition of optimal-layout
matrices; a true value does not prevent ordinary non-transposed multiplication.
[Khronos property contract](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeVectorPropertiesNV.html).

## Software (CPU) rendering

`VriGraphicsAPI_Software` renders **without a GPU** by running VRI's Vulkan backend on top of a
*software Vulkan implementation* — a CPU ICD that JITs SPIR-V shaders. This is the same approach
Chrome and the Android emulator use for their GPU-less fallback. It exposes the **full Vulkan
feature set** (the whole Vulkan column above) at CPU speed, and the device reports
`VriAdapterType_Software`.

**Selecting it.** Pass `VriGraphicsAPI_Software` to `vriCreateDevice`, or run the examples with
`VRI_API=software`. It is also the **last `Auto` fallback** on every non-web platform, so a machine
with no usable GPU still renders instead of failing outright. If no software Vulkan device is
present, a `Software` request returns `VriResult_Unsupported` — it never silently falls back to a
GPU, because "software" means the CPU path specifically.

**Providing the ICD (bring-your-own).** VRI does not bundle a software renderer; it uses whichever
software Vulkan ICD is on the system, resolved in this order: (1) a caller-set `VK_ICD_FILENAMES` /
`VK_DRIVER_FILES` (the standard Vulkan loader env vars) is respected as-is; (2) otherwise, a
**[SwiftShader](https://github.com/google/swiftshader)** manifest (`vk_swiftshader_icd.json`)
sitting next to the executable is selected automatically. If neither is found, the request fails
with a message naming both options.

Per platform:

- **Linux** — `sudo apt install mesa-vulkan-drivers` installs **lavapipe**; the loader discovers it
  automatically, so `VRI_API=software` just works with no env var. This is the standard headless-CI
  setup (equivalents: `dnf install mesa-vulkan-drivers`, `pacman -S vulkan-swrast`, …).

  ```sh
  sudo apt install -y mesa-vulkan-drivers
  VRI_API=software xmake run example-triangle
  ```

- **Windows** — download a Mesa build that includes lavapipe (e.g.
  [pal1000/mesa-dist-win](https://github.com/pal1000/mesa-dist-win/releases), the
  `mesa3d-<ver>-release-msvc.7z`), extract it, and point the loader at the ICD manifest:

  ```powershell
  $env:VK_ICD_FILENAMES = "C:\path\to\mesa\x64\lvp_icd.x86_64.json"
  $env:VRI_API = "software"
  xmake run example-triangle
  ```

  Or build **SwiftShader** and drop `vk_swiftshader.dll` + `vk_swiftshader_icd.json` next to the
  app for zero-config auto-discovery (no env var needed).

- **macOS** — build **SwiftShader** (`vk_swiftshader.dylib` + manifest) and either set
  `VK_ICD_FILENAMES` or place it beside the app. Note **MoltenVK is *not* a software renderer** — it
  maps Vulkan onto the Metal GPU; for a genuine no-GPU path use SwiftShader.

  ```sh
  cmake -S swiftshader -B swiftshader/build -DSWIFTSHADER_BUILD_TESTS=OFF
  cmake --build swiftshader/build --config Release
  export VK_ICD_FILENAMES=.../swiftshader/build/Darwin/vk_swiftshader_icd.json
  VRI_API=software xmake run example-triangle
  ```

The selection logic lives in `source/backend_vk/software_icd_vk.cpp`.
