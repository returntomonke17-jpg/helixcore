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
    GLuint vector_program, reduce_program, vector_tex[5], vector_fb[2];
    GLuint readback;
    int depth, groups;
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
    glUseProgram(g->program);
    glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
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

// A work item computes a 64-weight partial dot product. The second pass
// reduces partials so a single input vector still fills the execution units.
static const char vector_shader[] =
    "#version 330 core\n"
    "uniform usampler2D codes; uniform sampler2D inputs; out float result;"
    "vec4 unpack6(uint v){return vec4((uvec4(v)>>uvec4(0,6,12,18)) & 63u)-32.;}"
    "void main(){ int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y);"
    " int first=(y*16)%textureSize(inputs,0).x;"
    " float sum=0.;"
    " for(int i=0;i<4;i++){"
    "  uvec4 q=texelFetch(codes,ivec2(x,y*4+i),0);"
    "  uint w=(q.x>>24)|((q.y>>24)<<8)|((q.z>>24)<<16);"
    "  int j=first+4*i;"
    "  vec4 part=unpack6(q.x)*texelFetch(inputs,ivec2(j,0),0);"
    "  part+=unpack6(q.y)*texelFetch(inputs,ivec2(j+1,0),0);"
    "  part+=unpack6(q.z)*texelFetch(inputs,ivec2(j+2,0),0);"
    "  part+=unpack6(w)*texelFetch(inputs,ivec2(j+3,0),0);"
    "  sum+=dot(part,vec4(1))*uintBitsToFloat(q.w);"
    " } result=sum; }";

static const char q8_shader[] =
    "#version 330 core\n"
    "uniform isampler2D codes; uniform sampler2D inputs, scales; out float result;"
    "void main(){ int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y);"
    " int first=(y*16)%textureSize(inputs,0).x; float sum=0.;"
    " for(int i=0;i<2;i++){ vec4 part=vec4(0);"
    "  for(int j=0;j<8;j++){ int p=i*8+j;"
    "   part+=vec4(texelFetch(codes,ivec2(x,y*16+p),0))*texelFetch(inputs,ivec2(first+p,0),0);"
    "  } sum+=dot(part,vec4(1))*texelFetch(scales,ivec2(x,y*2+i),0).r;"
    " } result=sum; }";

static const char reduce_shader[] =
    "#version 330 core\n"
    "uniform sampler2D partials; uniform int count; out float result;"
    "void main(){ int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y); float sum=0.;"
    " for(int i=0;i<count;i++) sum+=texelFetch(partials,ivec2(x,y*count+i),0).r;"
    " result=sum; }";

static GLuint make_program(const char *source) {
    GLuint program = glCreateProgram();
    if (!attach(program, GL_VERTEX_SHADER, vertex) || !attach(program, GL_FRAGMENT_SHADER, source))
        return 0;
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    return ok ? program : 0;
}

static bool bind_gl(struct graphics *g) {
    EGLContext current = eglGetCurrentContext();
    if (current)
        return current == g->ctx;
    return eglBindAPI(EGL_OPENGL_API) && eglMakeCurrent(g->display, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx);
}

bool gl_vector_init(struct graphics *g, int k, int rows, const uint32_t *packed, const uint16_t *scales) {
    if (!bind_gl(g))
        return false;
    g->depth = k;
    g->groups = rows / 1024;
    g->vector_program = make_program(scales ? q8_shader : vector_shader);
    g->reduce_program = make_program(reduce_shader);
    if (!g->vector_program || !g->reduce_program)
        return false;
    glUseProgram(g->vector_program);
    glUniform1i(glGetUniformLocation(g->vector_program, "codes"), 0);
    glUniform1i(glGetUniformLocation(g->vector_program, "inputs"), 1);
    glUseProgram(g->reduce_program);
    glUniform1i(glGetUniformLocation(g->reduce_program, "partials"), 2);
    glUniform1i(glGetUniformLocation(g->reduce_program, "count"), k / 64);
    glGenTextures(4, g->vector_tex);
    if (scales) {
        glUseProgram(g->vector_program);
        glUniform1i(glGetUniformLocation(g->vector_program, "scales"), 4);
        glGenTextures(1, &g->vector_tex[4]);
        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[4]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, 1024, g->groups * k / 32, 0, GL_RED, GL_HALF_FLOAT, scales);
    }
    glGenFramebuffers(2, g->vector_fb);
    int heights[] = {g->groups * k / (scales ? 4 : 16), 1, g->groups * k / 64, g->groups};
    GLenum formats[] = {scales ? GL_RGBA8I : GL_RGBA32UI, GL_RGBA32F, GL_R32F, GL_R32F};
    for (int i = 0; i < 4; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, formats[i], i == 1 ? k / 4 : 1024, heights[i], 0,
                     i == 0   ? GL_RGBA_INTEGER
                     : i == 1 ? GL_RGBA
                              : GL_RED,
                     i == 0 ? (scales ? GL_BYTE : GL_UNSIGNED_INT) : GL_FLOAT, i == 0 ? packed : NULL);
        if (i >= 2) {
            glBindFramebuffer(GL_FRAMEBUFFER, g->vector_fb[i - 2]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g->vector_tex[i], 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                return false;
        }
    }
    glGenBuffers(1, &g->readback);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, g->readback);
    glBufferData(GL_PIXEL_PACK_BUFFER, rows * sizeof(float), NULL, GL_STREAM_READ);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    return !glGetError();
}

bool gl_vector_submit(struct graphics *g, const float *input, int rows) {
    g->groups = rows / 1024;
    if (!bind_gl(g))
        return false;
    if (g->vector_tex[4]) {
        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[4]);
    }
    for (int i = 0; i < 3; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[i]);
        if (i == 1)
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, g->depth / 4, 1, GL_RGBA, GL_FLOAT, input);
    }
    glUseProgram(g->vector_program);
    glBindFramebuffer(GL_FRAMEBUFFER, g->vector_fb[0]);
    glViewport(0, 0, 1024, g->groups * g->depth / 64);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glUseProgram(g->reduce_program);
    glBindFramebuffer(GL_FRAMEBUFFER, g->vector_fb[1]);
    glViewport(0, 0, 1024, g->groups);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    // Queue the transfer before the CPU starts its part of the projection.
    glBindBuffer(GL_PIXEL_PACK_BUFFER, g->readback);
    glReadPixels(0, 0, 1024, g->groups, GL_RED, GL_FLOAT, NULL);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glFlush();
    return !glGetError();
}

bool gl_vector_collect(struct graphics *g, float *out) {
    size_t bytes = g->groups * 1024 * sizeof(float);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, g->readback);
    const void *data = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, bytes, GL_MAP_READ_BIT);
    if (data)
        memcpy(out, data, bytes);
    bool ok = data && glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    return ok && !glGetError();
}
