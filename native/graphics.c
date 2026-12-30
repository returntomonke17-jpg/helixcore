// Desktop GL 3.3 via headless Mesa. A context is owned by one ggml backend.
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "graphics.h"

struct graphics {
    EGLDisplay display;
    EGLContext ctx;
    GLuint program, tex[6], fbo, vao;
    int width[6], height[6];
};

static const char vertex[] = "#version 330 core\n"
                             "void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
                             "gl_Position=vec4(2.*p-1.,0.,1.); }";

static const char fragment[] =
    "#version 330 core\n"
    "uniform sampler2D weights, inputs;"
    "layout(location=0) out vec4 r0; layout(location=1) out vec4 r1;"
    "layout(location=2) out vec4 r2; layout(location=3) out vec4 r3;"
    "void main(){ int x=int(gl_FragCoord.x)*4, y=int(gl_FragCoord.y)*4;"
    "vec4 a=vec4(0),b=vec4(0),c=vec4(0),d=vec4(0);"
    "ivec2 sz=textureSize(inputs,0);"
    "for(int i=0;i<sz.x;++i){"
    " mat4 w=mat4(texelFetch(weights,ivec2(i,x),0),texelFetch(weights,ivec2(i,x+1),0),"
    "             texelFetch(weights,ivec2(i,x+2),0),texelFetch(weights,ivec2(i,x+3),0));"
    " a+=texelFetch(inputs,ivec2(i,y),0)*w;"
    " b+=texelFetch(inputs,ivec2(i,min(y+1,sz.y-1)),0)*w;"
    " c+=texelFetch(inputs,ivec2(i,min(y+2,sz.y-1)),0)*w;"
    " d+=texelFetch(inputs,ivec2(i,min(y+3,sz.y-1)),0)*w;"
    "} r0=a;r1=b;r2=c;r3=d; }";

static bool attach(GLuint program, GLenum kind, const char *source) {
    GLuint shader = glCreateShader(kind);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok)
        glAttachShader(program, shader);
    glDeleteShader(shader);
    return ok;
}

void gl_stop(struct graphics *g) {
    if (!g)
        return;
    if (g->ctx) {
        if (eglGetCurrentContext() == g->ctx)
            eglMakeCurrent(g->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(g->display, g->ctx);
    }
    // EGL displays can be shared with unrelated contexts in the host.
    free(g);
}

struct graphics *gl_start(void) {
    struct graphics *g = calloc(1, sizeof(*g));
    if (!g)
        return NULL;
    if (eglGetCurrentContext() != EGL_NO_CONTEXT)
        goto fail;
    g->display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    EGLConfig config;
    EGLint count;
    const EGLint attrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION,
                              3,
                              EGL_CONTEXT_MINOR_VERSION,
                              3,
                              EGL_CONTEXT_OPENGL_PROFILE_MASK,
                              EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                              EGL_NONE};
    if (!eglInitialize(g->display, NULL, NULL) || !eglBindAPI(EGL_OPENGL_API) ||
        !eglChooseConfig(g->display, attrs, &config, 1, &count) || !count)
        goto fail;
    g->ctx = eglCreateContext(g->display, config, EGL_NO_CONTEXT, version);
    if (!g->ctx || !eglMakeCurrent(g->display, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx))
        goto fail;
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    if (!renderer || strstr(renderer, "llvmpipe") || strstr(renderer, "softpipe") ||
        strstr(renderer, "Software") || strstr(renderer, "SwiftShader"))
        goto fail;
    g->program = glCreateProgram();
    if (!attach(g->program, GL_VERTEX_SHADER, vertex) || !attach(g->program, GL_FRAGMENT_SHADER, fragment))
        goto fail;
    glLinkProgram(g->program);
    GLint ok = 0;
    glGetProgramiv(g->program, GL_LINK_STATUS, &ok);
    if (!ok)
        goto fail;
    glUseProgram(g->program);
    glUniform1i(glGetUniformLocation(g->program, "weights"), 0);
    glUniform1i(glGetUniformLocation(g->program, "inputs"), 1);
    glGenTextures(6, g->tex);
    glGenVertexArrays(1, &g->vao);
    glBindVertexArray(g->vao);
    glGenFramebuffers(1, &g->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
    // Exercise the actual shader, all four render targets and an uneven tail
    // before allowing the first model tensor to use this driver.
    const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float input[20], output[20] = {0};
    for (int i = 0; i < 20; i++)
        input[i] = (float)(i - 10);
    if (!gl_submit(g, identity, input, 4, 4, 5, NULL) || !gl_collect(g, output, 4))
        goto fail;
    for (int i = 0; i < 20; i++)
        if (input[i] != output[i])
            goto fail;
    fprintf(stderr, "helixcore: renderer=%s\n", renderer);
    return g;
fail:
    gl_stop(g);
    return NULL;
}

static void texture(struct graphics *g, int i, int w, int h, const float *data) {
    glActiveTexture(GL_TEXTURE0 + i);
    glBindTexture(GL_TEXTURE_2D, g->tex[i]);
    if (g->width[i] != w || g->height[i] != h) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, data);
        g->width[i] = w;
        g->height[i] = h;
    } else if (data) {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, data);
    }
}

bool gl_submit(struct graphics *g, const float *weights, const float *input, int k, int rows, int tokens,
               unsigned *cached) {
    if (eglGetCurrentContext() && eglGetCurrentContext() != g->ctx)
        return false;
    if (eglGetCurrentContext() != g->ctx &&
        (!eglBindAPI(EGL_OPENGL_API) || !eglMakeCurrent(g->display, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx)))
        return false;
    if (!cached) {
        texture(g, 0, k / 4, rows, weights);
    } else {
        glActiveTexture(GL_TEXTURE0);
        if (!*cached)
            glGenTextures(1, cached);
        glBindTexture(GL_TEXTURE_2D, *cached);
        if (weights) {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, k / 4, rows, 0, GL_RGBA, GL_FLOAT, weights);
        }
    }
    texture(g, 1, k / 4, tokens, input);
    GLenum outputs[4];
    for (int i = 0; i < 4; i++) {
        texture(g, 2 + i, rows / 4, (tokens + 3) / 4, NULL);
        outputs[i] = GL_COLOR_ATTACHMENT0 + i;
        glFramebufferTexture2D(GL_FRAMEBUFFER, outputs[i], GL_TEXTURE_2D, g->tex[2 + i], 0);
    }
    glDrawBuffers(4, outputs);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || glGetError())
        return false;
    glViewport(0, 0, rows / 4, (tokens + 3) / 4);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFlush();
    return !glGetError();
}

bool gl_collect(struct graphics *g, float *out, int stride) {
    // Four interleaved token streams. GL counts RGBA pixels, ggml counts floats.
    glPixelStorei(GL_PACK_ROW_LENGTH, stride);
    for (int i = 0; i < 4 && i < g->height[1]; i++) {
        glReadBuffer(GL_COLOR_ATTACHMENT0 + i);
        glReadPixels(0, 0, g->width[2], (g->height[1] - i + 3) / 4, GL_RGBA, GL_FLOAT, out + i * stride);
    }
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    return !glGetError();
}

void gl_detach(struct graphics *g) {
    if (g && eglGetCurrentContext() == g->ctx)
        eglMakeCurrent(g->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
}
