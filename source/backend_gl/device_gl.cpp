#include "device_gl.h"
#include "core_gl.h"
#include "pipeline_cache_gl.h"
#include "query_gl.h"
#include "swapchain_gl.h"

#include "core/imgui_vri.h" // backend-agnostic built-in ImGui renderer

#if defined(VRI_GL_EGL)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#else
#include <GLFW/glfw3.h>
#endif

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace vri::gl
{
    // OVR_multiview entry point (declared in gl_loader.h); loaded with glad by the first device, null
    // when the extension is absent.
    PFN_FramebufferTextureMultiviewOVR g_FramebufferTextureMultiviewOVR = nullptr;

#if defined(__EMSCRIPTEN__)
    namespace
    {
        // Emscripten's GLFW port keeps one window, the page's single WebGL context, and aborts the
        // program when asked for a second one. Set while a device owns that window.
        bool g_webWindowTaken = false;
    } // namespace
#endif

#if !defined(VRI_GL_ES_HEADERS)
    namespace
    {
        // The current context's version and extensions: what glad loads entry points for.
        struct GLCoverage
        {
            int                   version = 0; // major * 100 + minor
            std::set<std::string> extensions;
        };
        GLCoverage CurrentCoverage()
        {
            GLCoverage c;
            GLint      major = 0;
            GLint      minor = 0;
            GLint      count = 0;
            glGetIntegerv(GL_MAJOR_VERSION, &major);
            glGetIntegerv(GL_MINOR_VERSION, &minor);
            glGetIntegerv(GL_NUM_EXTENSIONS, &count);
            c.version = major * 100 + minor;
            for (GLint i = 0; i < count; ++i)
                c.extensions.insert(reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i))));
            return c;
        }

        // glad keeps one process-wide set of GL entry points, which only the current context may call
        // through, and loads those the loading context's version and extensions cover. A WGL pointer
        // is valid for contexts of the driver it came from, so a process serves one GL driver: each
        // later device first checks that its context resolves the loaded entry points to the same
        // addresses, then loads again only when its context covers more (a desktop 4.6 context after
        // an ES 3.2 one) - a reload stores the same addresses into the loaded pointers and fills in
        // the new ones, and devices of one configuration never rewrite pointers another thread calls.
        // Returns null on success, else why the context cannot be used.
        const char* LoadGLFunctions(GLADloadproc load)
        {
            static std::mutex     mutex;
            static bool           loaded = false;
            static GLCoverage     coverage;
            const std::lock_guard lock(mutex);
            if (loaded)
            {
                // Driver entry points (not opengl32/libGL exports) from each part of the command path.
                const struct
                {
                    const char* name;
                    void*       loaded;
                } probes[] = {
                    {"glCreateShader", reinterpret_cast<void*>(glCreateShader)},
                    {"glGenBuffers", reinterpret_cast<void*>(glGenBuffers)},
                    {"glBindFramebuffer", reinterpret_cast<void*>(glBindFramebuffer)},
                    {"glBlitFramebuffer", reinterpret_cast<void*>(glBlitFramebuffer)},
                    {"glFenceSync", reinterpret_cast<void*>(glFenceSync)},
                };
                for (const auto& probe : probes)
                {
                    if (load(probe.name) != probe.loaded)
                        return "this context belongs to a different GL driver than the process's first GL device; "
                               "one process can drive one GL driver";
                }
                GLCoverage current = CurrentCoverage();
                bool       covered = current.version <= coverage.version;
                for (const std::string& extension : current.extensions)
                    covered = covered && coverage.extensions.count(extension) != 0;
                if (covered)
                    return nullptr;
            }
            if (!gladLoadGLLoader(load))
                return "gladLoadGLLoader failed";
            if (!g_FramebufferTextureMultiviewOVR)
                g_FramebufferTextureMultiviewOVR = reinterpret_cast<PFN_FramebufferTextureMultiviewOVR>(
                    load("glFramebufferTextureMultiviewOVR")); // OVR_multiview (null if absent)
            GLCoverage current = CurrentCoverage();
            coverage.version   = std::max(coverage.version, current.version);
            coverage.extensions.insert(current.extensions.begin(), current.extensions.end());
            loaded = true;
            return nullptr;
        }
    } // namespace
#endif

    DeviceGL::~DeviceGL()
    {
#if defined(VRI_GL_EGL)
        if (m_eglDisplay)
        {
            for (auto& [key, fbo] : m_fboCache) // context still current here
                glDeleteFramebuffers(1, &fbo);
            m_fboCache.clear();
            EGLDisplay dpy = static_cast<EGLDisplay>(m_eglDisplay);
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (m_eglSurface)
                eglDestroySurface(dpy, static_cast<EGLSurface>(m_eglSurface));
            if (m_eglContext)
                eglDestroyContext(dpy, static_cast<EGLContext>(m_eglContext));
            eglTerminate(dpy);
        }
#else
        if (m_window)
        {
            for (auto& [key, fbo] : m_fboCache)
                glDeleteFramebuffers(1, &fbo);
            m_fboCache.clear();
            glfwMakeContextCurrent(nullptr);
            glfwDestroyWindow(m_window);
#if defined(__EMSCRIPTEN__)
            g_webWindowTaken = false;
#endif
        }
        // Intentionally not calling glfwTerminate() (another device may exist).
#endif
    }

    GLuint DeviceGL::AcquireFbo(const FboKey& key, bool& isNew)
    {
        auto it = m_fboCache.find(key);
        if (it != m_fboCache.end())
        {
            isNew = false;
            return it->second;
        }
        GLuint fbo = 0;
#if !defined(VRI_GL_ES_HEADERS)
        // DSA (4.5) requires glCreateFramebuffers so the object exists before any
        // glNamedFramebuffer* call; the classic path uses gen + bind-to-configure.
        // (glCreateFramebuffers isn't declared in the Emscripten GLES3 headers.)
        if (m_features.dsa)
            glCreateFramebuffers(1, &fbo);
        else
#endif
            glGenFramebuffers(1, &fbo);
        m_fboCache.emplace(key, fbo);
        isNew = true;
        return fbo;
    }

    void DeviceGL::EvictFbosReferencing(GLuint glId)
    {
        for (auto it = m_fboCache.begin(); it != m_fboCache.end();)
        {
            bool refs = it->first.depthId == glId;
            for (uint32_t i = 0; i < it->first.colorCount && !refs; ++i)
                refs = it->first.colorId[i] == glId;
            if (refs)
            {
                glDeleteFramebuffers(1, &it->second);
                it = m_fboCache.erase(it);
            }
            else
                ++it;
        }
    }

    namespace
    {
        // Whether the current context advertises `name`. GL 3.0+/ES 3.0+ only expose
        // the indexed form, which is the baseline this backend requests everywhere.
        bool HasGLExtension(const char* name)
        {
            GLint count = 0;
            glGetIntegerv(GL_NUM_EXTENSIONS, &count);
            for (GLint i = 0; i < count; ++i)
            {
                const char* e = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
                if (e && std::strcmp(e, name) == 0)
                    return true;
            }
            return false;
        }
    } // namespace

    void DeviceGL::ReportError(const char* message) const { Diagnostic(VriMessageSeverity_Error, message); }
    void DeviceGL::ReportWarning(const char* message) const { Diagnostic(VriMessageSeverity_Warning, message); }

    void DeviceGL::Diagnostic(VriMessageSeverity severity, const char* message) const
    {
        if (m_callback.MessageCallback)
            m_callback.MessageCallback(m_callback.userArg, severity, message);
        else
            std::fprintf(stderr, "[VRI/GL] %s\n", message);
    }

#if !defined(VRI_GL_ES_HEADERS)
    // KHR_debug message pump (desktop GL 4.3+): forward the driver's diagnostics to the app
    // callback. WebGL2/ES has no glDebugMessageCallback, so this is desktop-only.
    namespace
    {
        void APIENTRY GLDebugCallback(GLenum /*source*/,
                                      GLenum type,
                                      GLuint /*id*/,
                                      GLenum severity,
                                      GLsizei /*length*/,
                                      const GLchar* message,
                                      const void*   userParam)
        {
            if (severity == GL_DEBUG_SEVERITY_NOTIFICATION)
                return; // too chatty (buffer-mapped hints etc.)
            // Performance / "other" messages are benign hints (e.g. a DYNAMIC_DRAW buffer moved
            // VIDEO<->HOST, or pixel-transfer sync) that fire every frame for normal patterns like
            // ImGui's per-frame buffers. Surface only actual correctness issues, not perf noise.
            if (type == GL_DEBUG_TYPE_PERFORMANCE || type == GL_DEBUG_TYPE_OTHER || type == GL_DEBUG_TYPE_MARKER ||
                type == GL_DEBUG_TYPE_PUSH_GROUP || type == GL_DEBUG_TYPE_POP_GROUP)
                return;
            const auto* dev = static_cast<const DeviceGL*>(userParam);
            if (!dev)
                return;
            const VriMessageSeverity s = (severity == GL_DEBUG_SEVERITY_HIGH || type == GL_DEBUG_TYPE_ERROR ||
                                          type == GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR) ?
                                             VriMessageSeverity_Error :
                                             VriMessageSeverity_Warning;
            dev->Diagnostic(s, message ? message : "<null>");
        }
    } // namespace
#endif

#if defined(VRI_GL_EGL)
    // EGL_MESA_platform_surfaceless lets us obtain a display with no X11/Wayland/GBM, so
    // the context comes up over a headless SSH session. These tokens live in recent
    // <EGL/eglext.h> / EGL 1.5; declare them if the SDK is older.
#if !defined(EGL_PLATFORM_SURFACELESS_MESA)
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif
#if !defined(EGL_PLATFORM_WAYLAND_EXT)
#define EGL_PLATFORM_WAYLAND_EXT 0x31D8
#endif
#if !defined(EGL_CONTEXT_MAJOR_VERSION)
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#endif
#if !defined(EGL_CONTEXT_MINOR_VERSION)
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#endif
#if !defined(EGL_CONTEXT_OPENGL_PROFILE_MASK)
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#endif
#if !defined(EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT)
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#endif

    // On Linux the GL backend gets its context from EGL for BOTH desktop GL and native GLES
    // (no GLFW), so one path serves Wayland and X11 and headless. m_es selects the client API.
    bool DeviceGL::InitEGL(const void* nativeDisplay)
    {
        const bool es = m_es;
        // Display selection, in order of preference:
        //  1. Wayland: the app handed us its wl_display (nativeDisplay). EGL must use the
        //     SAME connection for the context and the window surface, so bind that exact
        //     display via the Wayland platform - this is what makes windowed present work.
        //  2. A running X11 server (DISPLAY): the default display can make window surfaces;
        //     X11 window IDs are valid across connections, so no shared handle is needed.
        //  3. Headless (no display server): the surfaceless platform, rendering into FBOs.
        auto getPlatformDisplay =
            reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
        const bool haveX11 = std::getenv("DISPLAY") != nullptr;
#if defined(__ANDROID__)
        // Android's default display makes window surfaces from an ANativeWindow.
        const bool haveWindowSystem = true;
#else
        const bool haveWindowSystem = nativeDisplay != nullptr || haveX11;
#endif
        EGLDisplay dpy = EGL_NO_DISPLAY;
        if (nativeDisplay) // Wayland: bind the app's wl_display
        {
            if (getPlatformDisplay)
                dpy = getPlatformDisplay(EGL_PLATFORM_WAYLAND_EXT, const_cast<void*>(nativeDisplay), nullptr);
            if (dpy == EGL_NO_DISPLAY)
                dpy = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(const_cast<void*>(nativeDisplay)));
        }
        if (dpy == EGL_NO_DISPLAY && haveX11)
            dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (dpy == EGL_NO_DISPLAY && getPlatformDisplay) // headless
            dpy = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        if (dpy == EGL_NO_DISPLAY)
            dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY); // last-resort implementation default
        if (dpy == EGL_NO_DISPLAY)
        {
            ReportError("EGL: no display available");
            return false;
        }

        EGLint eglMajor = 0, eglMinor = 0;
        if (!eglInitialize(dpy, &eglMajor, &eglMinor))
        {
            ReportError("EGL: eglInitialize failed");
            return false;
        }
        if (!eglBindAPI(es ? EGL_OPENGL_ES_API : EGL_OPENGL_API))
        {
            ReportError("EGL: eglBindAPI failed");
            eglTerminate(dpy);
            return false;
        }

        // A renderable RGBA8 config. We render into VRI's own FBO textures (depth is a separate
        // VRI texture), so the default framebuffer needs no depth/stencil. ES advertises via
        // EGL_OPENGL_ES2_BIT (covers ES3 on EGL <= 1.4); desktop GL via EGL_OPENGL_BIT. Require a
        // pbuffer surface first; if the (surfaceless) display has none, retry without it.
        const EGLint renderableType = es ? EGL_OPENGL_ES2_BIT : EGL_OPENGL_BIT;
        EGLConfig    cfg            = nullptr;
        EGLint       nCfg           = 0;
        auto         chooseConfig   = [&](EGLint surfaceType) {
            const EGLint a[] = {
                EGL_SURFACE_TYPE,
                surfaceType,
                EGL_RENDERABLE_TYPE,
                renderableType,
                EGL_RED_SIZE,
                8,
                EGL_GREEN_SIZE,
                8,
                EGL_BLUE_SIZE,
                8,
                EGL_ALPHA_SIZE,
                8,
                EGL_NONE,
            };
            return eglChooseConfig(dpy, a, &cfg, 1, &nCfg) && nCfg > 0;
        };
        // Window-capable config when presenting; pbuffer otherwise. Fall back to any config.
        const EGLint preferred = haveWindowSystem ? (EGL_WINDOW_BIT | EGL_PBUFFER_BIT) : EGL_PBUFFER_BIT;
        if (!chooseConfig(preferred) && !chooseConfig(EGL_PBUFFER_BIT) && !chooseConfig(EGL_DONT_CARE))
        {
            ReportError("EGL: no matching config");
            eglTerminate(dpy);
            return false;
        }

        EGLContext ctx = EGL_NO_CONTEXT;
        if (es)
        {
            const EGLint ctxAttr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE}; // highest 3.x the driver grants
            ctx                    = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttr);
        }
        else
        {
            // Desktop GL: request the highest core context the driver grants, descending. Core
            // profile is 3.2+, so the oldest fallback omits it. (Mirrors the desktop GLFW hints.)
            static const struct
            {
                EGLint major, minor;
                bool   core;
            } kVers[] = {
                {4, 6, true},
                {4, 5, true},
                {4, 3, true},
                {4, 1, true},
                {3, 3, true},
                {3, 1, false},
            };
            for (const auto& v : kVers)
            {
                EGLint a[9];
                int    i = 0;
                a[i++]   = EGL_CONTEXT_MAJOR_VERSION;
                a[i++]   = v.major;
                a[i++]   = EGL_CONTEXT_MINOR_VERSION;
                a[i++]   = v.minor;
                if (v.core)
                {
                    a[i++] = EGL_CONTEXT_OPENGL_PROFILE_MASK;
                    a[i++] = EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT;
                }
                a[i++] = EGL_NONE;
                ctx    = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, a);
                if (ctx != EGL_NO_CONTEXT)
                    break;
            }
        }
        if (ctx == EGL_NO_CONTEXT)
        {
            ReportError("EGL: eglCreateContext failed");
            eglTerminate(dpy);
            return false;
        }

        // Render-to-FBO only: try a surfaceless make-current first (EGL_KHR_surfaceless_context),
        // falling back to a 1x1 pbuffer where that extension is absent.
        EGLSurface surf = EGL_NO_SURFACE;
        if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx))
        {
            const EGLint pb[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
            surf              = eglCreatePbufferSurface(dpy, cfg, pb);
            if (surf == EGL_NO_SURFACE || !eglMakeCurrent(dpy, surf, surf, ctx))
            {
                ReportError("EGL: eglMakeCurrent failed (surfaceless and pbuffer)");
                if (surf != EGL_NO_SURFACE)
                    eglDestroySurface(dpy, surf);
                eglDestroyContext(dpy, ctx);
                eglTerminate(dpy);
                return false;
            }
        }

        m_eglDisplay = dpy;
        m_eglContext = ctx;
        m_eglSurface = surf;
        m_eglConfig  = cfg;

#if !defined(VRI_GL_NATIVE_ES)
        // Desktop GL via EGL: the command path uses real GL entry points, so load glad through
        // eglGetProcAddress (EGL_KHR_get_all_proc_addresses returns core functions too). The
        // native-ES build links libGLESv2 directly and needs no loader.
        if (const char* failure = LoadGLFunctions(reinterpret_cast<GLADloadproc>(eglGetProcAddress)))
        {
            ReportError(failure);
            return false;
        }
#endif
        return true;
    }
#endif // VRI_GL_EGL

    VriResult DeviceGL::Init(const VriDeviceCreationDesc& desc)
    {
        if (desc.callbackInterface)
            m_callback = *desc.callbackInterface;
        if (desc.enabledFeatures && desc.bestEffort == VRI_FALSE)
        {
            const std::string message =
                "requested features are not supported by OpenGL: " + core::FeatureNames(desc.enabledFeatures);
            ReportError(message.c_str());
            return VriResult_Unsupported;
        }

        m_api = desc.graphicsAPI;
#if defined(VRI_GL_ES_HEADERS)
        // The only GL here is the ES profile: WebGL2 (== GLES3) in the browser, or native
        // OpenGL ES on the embedded build. Honor a VriGraphicsAPI_OpenGL request as ES too,
        // otherwise the desktop-GL paths run against an ES context and abort (real buffer
        // mapping "glMapBufferRange access must include INVALIDATE_*", ESSL 430, ...).
        m_es = true;
#else
        m_es = (desc.graphicsAPI == VriGraphicsAPI_OpenGLES);
#endif
        // The command path is the GLES3/WebGL2-compatible (non-DSA) subset, which
        // also runs on desktop GL. We still create a 4.x core context on desktop
        // so debug tooling and future fast-paths are available. ESSL 300 (ES 3.0)
        // is the WebGL2 baseline; ES 3.1 / ESSL 310 isn't available in WebGL2.
        // Desktop uses GLSL 430 so compute shaders (SSBO + local_size) transpile.
        m_shaderVersion = m_es ? 300u : 430u;

#if defined(VRI_GL_EGL)
        // Linux: bring up the context via EGL (no GLFW) for both desktop GL and native GLES -
        // one path for Wayland, X11, and headless. InitEGL makes it current; the shared code
        // below (VAO, FillDeviceDesc, ...) then runs.
        if (!InitEGL(desc.nativeDisplay))
            return VriResult_Failure;
#else
#if defined(__EMSCRIPTEN__)
        // WebGL needs the browser's window and document: Emscripten's glfwInit touches `window`
        // and would throw out of the whole program elsewhere (node, a worker).
        if (!EM_ASM_INT({ return typeof window != 'undefined' && typeof document != 'undefined'; }))
        {
            ReportWarning("WebGL needs a browser window; this environment has none");
            return VriResult_Unsupported;
        }
        if (g_webWindowTaken)
        {
            ReportWarning("The page has one WebGL context and another GL device owns it; destroy that device first");
            return VriResult_Unsupported;
        }
#endif
        if (!glfwInit())
        {
            ReportError("glfwInit failed");
            return VriResult_Failure;
        }

        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
#if defined(__EMSCRIPTEN__)
        // Opaque canvas: a swapchain backbuffer is opaque, but a WebGL2 context defaults to
        // an alpha canvas, so low fragment alpha would make the page show through (the cube
        // looks transparent / "empty"). 0 alpha bits => the browser composites it opaque.
        glfwWindowHint(GLFW_ALPHA_BITS, 0);
#endif
        if (m_es)
        {
            glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_ES_API);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0); // WebGL2 == ES 3.0
        }
        else
        {
#if defined(__APPLE__)
            // Apple froze OpenGL at 4.1 (core profile), and macOS only grants a core
            // profile >= 3.2 when GLFW_OPENGL_FORWARD_COMPAT is set. DetectFeatures then
            // derives the (lower) capability tiers from the actual 4.1 context.
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
            glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#else
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
#endif
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        }

        m_window = glfwCreateWindow(1, 1, "vri-gl", nullptr, nullptr);
        if (!m_window)
        {
#if defined(__EMSCRIPTEN__)
            // Emscripten's GLFW3 port does not export glfwGetError.
            ReportError("glfwCreateWindow: WebGL context creation failed");
            return VriResult_Failure;
#else
            const char* reason = nullptr;
            const int   error  = glfwGetError(&reason);
            const bool  unsupported =
                error == GLFW_API_UNAVAILABLE || error == GLFW_VERSION_UNAVAILABLE || error == GLFW_FORMAT_UNAVAILABLE;
            if (unsupported)
            {
                ReportWarning(reason ? reason : "The requested OpenGL context is unavailable");
                return VriResult_Unsupported;
            }
            ReportError(reason ? reason : "glfwCreateWindow failed");
            return VriResult_Failure;
#endif
        }
        glfwMakeContextCurrent(m_window);
#if defined(__EMSCRIPTEN__)
        g_webWindowTaken = true;
#endif

#if !defined(__EMSCRIPTEN__)
        // On Emscripten the GLES3/WebGL2 symbols are provided directly; only native
        // platforms need a runtime loader.
        if (const char* failure = LoadGLFunctions(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
        {
            ReportError(failure);
            return VriResult_Failure;
        }
#endif
#endif // !VRI_GL_EGL (GLFW context bring-up)

#if !defined(VRI_GL_ES_HEADERS)
        // KHR_debug (GL 4.3+): forward driver diagnostics to the app callback. Synchronous so
        // the message arrives at the offending call. WebGL2/ES has no glDebugMessageCallback.
        if (desc.enableValidation && glDebugMessageCallback)
        {
            glEnable(GL_DEBUG_OUTPUT);
            glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
            glDebugMessageCallback(GLDebugCallback, this);
            m_debugOutput = true;
        }
#endif
        if (desc.enableValidation && !m_debugOutput)
            ReportWarning("validation was requested, but this GL context has no debug output (KHR_debug); the "
                          "device runs without driver validation messages");

        // GL core (and GLES) require a VAO bound for any draw. Non-DSA: gen+bind.
        glGenVertexArrays(1, &m_vao);
        glBindVertexArray(m_vao);

        m_queue.device = this;
        FillDeviceDesc(); // queries the GL version
        m_desc.coordinates = desc.coordinates;
        DetectFeatures(); // derives the desktop-GL capability tiers from it

        // Coordinate system: on GL 4.5+ use the native VRI convention via glClipControl
        // (top-left origin + depth [0,1], matching Vulkan/WebGPU) - no per-vertex flip,
        // and depth is exact rather than the [-1,1]->[0,1] compression. ES/WebGL2 and
        // pre-4.5 desktop have no glClipControl, so they flip clip-space Y in-shader
        // (SPIRV-Cross flip_vert_y); both conventions read back top-left identically.
#if !defined(VRI_GL_ES_HEADERS)
        if (m_features.clipControl)
            glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE);
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS); // filter across cube faces (always on in WebGL2/core ES3)
        // Desktop GL encodes writes into sRGB attachments only with this on (GLES and WebGL always do). The
        // byte-moving paths turn it off while they run (RawFramebufferBytesGL).
        if (!m_es)
            glEnable(GL_FRAMEBUFFER_SRGB);
#endif

        FillRegistry();
        return VriResult_Success;
    }

    void DeviceGL::FillDeviceDesc()
    {
        m_desc = {};
        // Report the resolved profile, not just what was requested: an OpenGL request that
        // ran as ES (native-ES build / WebGL2 / an explicit ES context) reports OpenGLES, so
        // the app can label it honestly ("OpenGL ES" vs "OpenGL" / "WebGL") with the version.
        m_desc.graphicsAPI      = m_es ? VriGraphicsAPI_OpenGLES : VriGraphicsAPI_OpenGL;
        m_desc.nativeAPI        = m_desc.graphicsAPI;
        m_desc.nativeValidation = m_debugOutput ? VRI_TRUE : VRI_FALSE;
        // No VriFeatureBits feature exists on OpenGL: a best-effort request is granted nothing.
        m_desc.enabledFeatures = 0;

        const char* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        if (renderer)
            std::strncpy(m_desc.adapter.name, renderer, sizeof(m_desc.adapter.name) - 1);
        m_desc.adapter.type = VriAdapterType_Unknown;

        // GL_MAJOR/MINOR_VERSION are core in GL 3.0+ and GLES 3.0+ (and avoid the
        // glad-specific GLVersion global, which is absent on Emscripten).
        GLint v = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &v);
        m_desc.apiVersionMajor = static_cast<uint32_t>(v);
        glGetIntegerv(GL_MINOR_VERSION, &v);
        m_desc.apiVersionMinor = static_cast<uint32_t>(v);

        // Match the GLSL version to the actual context: for GL >= 3.3 the GLSL #version
        // equals the GL version (4.1 -> 410, 4.6 -> 460). The 430 default assumed a >= 4.3
        // context; on macOS GL 4.1 (max GLSL 410) that #version is rejected. SPIR-V-Cross
        // emits binding-less GLSL here (bindings set via the GL API), so 410 is fine for
        // graphics; compute/SSBO (needs 430) stay gated off by hasComputeShader.
        if (!m_es && m_desc.apiVersionMajor >= 3)
            m_shaderVersion = m_desc.apiVersionMajor * 100u + m_desc.apiVersionMinor * 10u;

        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &v);
        m_desc.texture2DMaxDim = static_cast<uint32_t>(v);
        glGetIntegerv(GL_MAX_3D_TEXTURE_SIZE, &v);
        m_desc.texture3DMaxDim = static_cast<uint32_t>(v);
        glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &v);
        m_desc.textureArrayLayerMaxNum = static_cast<uint32_t>(v);
        glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &v);
        m_desc.attachmentColorMaxNum = static_cast<uint32_t>(v);
        GLint viewportDims[2]        = {0, 0};             // GL_MAX_VIEWPORT_DIMS returns TWO ints (w, h) - a
        glGetIntegerv(GL_MAX_VIEWPORT_DIMS, viewportDims); // single &v would overflow the stack
        m_desc.attachmentMaxDim = static_cast<uint32_t>(viewportDims[0]);
        m_desc.viewportMaxNum   = 1;
        for (int t = 0; t < VriQueueType_Count; ++t)
            m_desc.queueCount[t] = 1;
        // One context runs every queue type's work in order.
        m_desc.hasAsyncComputeQueue = VRI_FALSE;
        // Compute needs desktop GL 4.3+ or GLES 3.1+. WebGL2 (== ES 3.0) has no
        // compute, so report it honestly (the validation layer + CreateComputePipeline
        // gate on this).
        const uint32_t major = m_desc.apiVersionMajor, minor = m_desc.apiVersionMinor;
        bool computeOk = m_es ? (major > 3 || (major == 3 && minor >= 1)) : (major > 4 || (major == 4 && minor >= 3));
#if defined(VRI_GL_NATIVE_ES)
        // The native-ES build currently shares WebGL2's command path, where CmdDispatch is a
        // no-op. Report compute unavailable so it fails loudly rather than silently doing
        // nothing (ES 3.1 compute is a follow-up - flip this on with the dispatch path).
        computeOk = false;
#endif
        m_desc.hasComputeShader  = computeOk ? VRI_TRUE : VRI_FALSE;
        m_desc.hasGeometryShader = m_es ? VRI_FALSE : VRI_TRUE; // GLES has no geometry shaders
        m_desc.hasTessellation   = m_es ? VRI_FALSE : VRI_TRUE; // desktop GL only (GLES3/WebGL2 has none)
        // Desktop GL has native timer queries (ARB_timer_query, core 3.3; ticks are nanoseconds).
        // Require GL 4.4 so CmdCopyQueries can resolve into a buffer via a query buffer object
        // (ARB_query_buffer_object, core 4.4). GLES/WebGL lack a core timer query entirely.
#if !defined(VRI_GL_ES_HEADERS)
        const bool timerOk                = !m_es && (major > 4 || (major == 4 && minor >= 4));
        m_desc.hasTimestampQueries        = timerOk ? VRI_TRUE : VRI_FALSE;
        m_desc.timestampPeriodNanoseconds = timerOk ? 1.0f : 0.0f;
        // Pipeline-statistics queries via ARB_pipeline_statistics_query (core 4.6): 11 GL query objects.
        m_desc.hasPipelineStatistics = (!m_es && (major > 4 || (major == 4 && minor >= 6))) ? VRI_TRUE : VRI_FALSE;
        // GPU-driven draw count via glMultiDraw*IndirectCount (ARB_indirect_parameters, core 4.6).
        m_desc.hasDrawIndirectCount = (!m_es && (major > 4 || (major == 4 && minor >= 6))) ? VRI_TRUE : VRI_FALSE;
        // Storage-buffer clear via glClearBufferSubData (ARB_clear_buffer_object, core 4.3).
        m_desc.hasClearStorageBuffer = (!m_es && (major > 4 || (major == 4 && minor >= 3))) ? VRI_TRUE : VRI_FALSE;
        // Storage-texture clear via glClearTexImage (ARB_clear_texture, core 4.4).
        m_desc.hasClearStorageTexture = (!m_es && (major > 4 || (major == 4 && minor >= 4))) ? VRI_TRUE : VRI_FALSE;
#endif
        // Multiview (single-pass layered rendering) via GL_OVR_multiview2 - available on desktop GL
        // AND GLES (the key path for standalone VR). Needs the loaded entry point + the multiview2
        // extension (gl_ViewID_OVR with view-dependent control flow, which spirv-cross emits) + >=2
        // views. (WebGL2/Emscripten has no proc loader here, so the pointer stays null = unsupported.)
        const bool hasMv2   = HasGLExtension("GL_OVR_multiview2");
        GLint      maxViews = 0;
        if (g_FramebufferTextureMultiviewOVR && hasMv2)
            glGetIntegerv(GL_MAX_VIEWS_OVR, &maxViews);
        const bool multiviewOk = g_FramebufferTextureMultiviewOVR != nullptr && hasMv2 && maxViews >= 2;
        m_desc.hasMultiview    = multiviewOk ? VRI_TRUE : VRI_FALSE;
        m_desc.maxViewCount    = multiviewOk ? static_cast<uint32_t>(maxViews) : 0u;
    }

    void DeviceGL::DetectFeatures()
    {
        GlFeatures f {};
        f.major            = m_desc.apiVersionMajor;
        f.minor            = m_desc.apiVersionMinor;
        const auto atLeast = [&](uint32_t mj, uint32_t mn) { return f.major > mj || (f.major == mj && f.minor >= mn); };
        // Desktop GL only: pick the highest path each version unlocks. ES/WebGL2 keep
        // every flag false (the LCD paths). Version gating is sufficient on the core
        // context we request; extension scanning can refine this later if needed.
        if (!m_es)
        {
            f.baseInstance      = atLeast(4, 2);
            f.separateAttrib    = atLeast(4, 3);
            f.drawIndirect      = atLeast(4, 3);
            f.bufferStorage     = atLeast(4, 4);
            f.clipControl       = atLeast(4, 5);
            f.dsa               = atLeast(4, 5);
            f.spirvIngest       = atLeast(4, 6); // ARB_gl_spirv is core in 4.6
            f.drawIndirectCount = atLeast(4, 6); // ARB_indirect_parameters (glMultiDraw*IndirectCount)
            f.textureStorage    = atLeast(4, 2); // glTexStorage*; macOS GL 4.1 lacks it -> glTexImage*
#if !defined(VRI_GL_ES_HEADERS)
            // Pipeline cache via program binaries (ARB_get_program_binary, core 4.1). Require at
            // least one supported binary format - some drivers advertise the API but zero formats.
            GLint binFormats = 0;
            glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &binFormats);
            f.programBinary = atLeast(4, 1) && binFormats > 0;
#endif
            f.colorBufferFloat     = atLeast(3, 0); // core since GL 3.0
            f.colorBufferHalfFloat = atLeast(3, 0);
            f.floatBlend           = atLeast(3, 0);
            f.imageLoadStore       = atLeast(4, 2); // glBindImageTexture (macOS GL 4.1 misses it)
            f.copyImage            = atLeast(4, 3);
            f.cubeMapArray         = atLeast(4, 0);
        }
        else
        {
            // ES/WebGL2: a float texture is sampleable but only renderable with an
            // extension, and the storage-texture binding path is compiled out here.
            // EXT_color_buffer_float covers both widths; the half-float extension is
            // the narrower one an ES 3.0 context may have on its own.
            f.colorBufferFloat     = HasGLExtension("GL_EXT_color_buffer_float");
            f.colorBufferHalfFloat = f.colorBufferFloat || HasGLExtension("GL_EXT_color_buffer_half_float");
            // Renderable does not imply blendable here: EXT_float_blend is the one that
            // permits blending into a 32-bit float target.
            f.floatBlend = HasGLExtension("GL_EXT_float_blend");
        }
#if defined(VRI_GL_ES_HEADERS)
        f.imageLoadStore = false; // the binding path does not exist in this build
#endif
        // Block-compressed families, as this context reports them. WebGL names its extensions WEBGL_* and EXT_*,
        // which Emscripten lists with a GL_ prefix.
        f.s3tc =
            HasGLExtension("GL_EXT_texture_compression_s3tc") || HasGLExtension("GL_WEBGL_compressed_texture_s3tc");
        f.rgtc = (!m_es && atLeast(3, 0)) || HasGLExtension("GL_EXT_texture_compression_rgtc");
        f.bptc = (!m_es && atLeast(4, 2)) || HasGLExtension("GL_ARB_texture_compression_bptc") ||
                 HasGLExtension("GL_EXT_texture_compression_bptc");
#if defined(__EMSCRIPTEN__)
        f.etc2 = HasGLExtension("GL_WEBGL_compressed_texture_etc");
#else
        f.etc2 = m_es || atLeast(4, 3);
#endif
        f.astc =
            HasGLExtension("GL_KHR_texture_compression_astc_ldr") || HasGLExtension("GL_WEBGL_compressed_texture_astc");
        if (!f.textureStorage) // the glTexImage* fallback (macOS GL 4.1) cannot allocate compressed storage
        {
            f.s3tc = false;
            f.rgtc = false;
            f.bptc = false;
            f.etc2 = false;
            f.astc = false;
        }
        m_features = f;
    }

    void DeviceGL::FillRegistry()
    {
        m_registry.Register(VRI_INTERFACE_CORE, GetCoreInterfaceGL(), sizeof(VriCoreInterface));
        // Presentation: Win32 WGL (desktop) + Web canvas (Emscripten). Other desktop
        // platforms register the interface but report Unsupported at CreateSwapChain.
        m_registry.Register(VRI_INTERFACE_SWAPCHAIN, GetSwapChainInterfaceGL(), sizeof(VriSwapChainInterface));
        m_registry.Register(VRI_INTERFACE_QUERY, GetQueryInterfaceGL(), sizeof(VriQueryInterface));
        m_registry.Register(VRI_INTERFACE_IMGUI, core::GetImguiInterface(), sizeof(VriImguiInterface));
        // Pipeline cache emulated via program binaries; desktop GL only (GLES/WebGL2 expose no
        // program-binary API), so register it only where the cap was detected.
        if (m_features.programBinary)
            m_registry.Register(
                VRI_INTERFACE_PIPELINE_CACHE, GetPipelineCacheInterfaceGL(), sizeof(VriPipelineCacheInterface));
    }

    core::DeviceBase* CreateDevice(const VriDeviceCreationDesc& desc, VriResult& outResult)
    {
        DeviceGL* device = new DeviceGL();
        outResult        = device->Init(desc);
        if (outResult != VriResult_Success)
        {
            delete device;
            return nullptr;
        }
        return device;
    }
} // namespace vri::gl
