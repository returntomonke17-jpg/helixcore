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
#include "ggml.h"

struct graphics {
    EGLDisplay display;
    EGLContext ctx;
    GLuint program, tex[6], fbo, vao;
    int width[6], height[6];
    GLuint vector_program, reduce_program, vector_tex[5], vector_fb[2];
    GLuint readback;
    GLuint q4_program, q4_fb, q4_out, q4_pbo;
    int q4_rows;
    GLuint attn[3], atlas[7], attention_fb;
    int aw[7], ah[7];
    int depth, groups, partial_width;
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

// One fragment consumes one complete Q6_K block. Four sets of 16 codes
// occupy three texels. Each texel column belongs to a single vocabulary row.
static const char vector_shader[] =
    "#version 330 core\n"
    "uniform usampler2D codes; uniform sampler2D inputs, scales; out float result;"
    "vec4 unpack6(uint v){return vec4((uvec4(v)>>uvec4(0,6,12,18)) & 63u)-32.;}"
    "float group16(uvec3 q,int j){"
    " uint w=(q.x>>24)|((q.y>>24)<<8)|((q.z>>24)<<16);"
    " vec4 part=unpack6(q.x)*texelFetch(inputs,ivec2(j,0),0);"
    " part+=unpack6(q.y)*texelFetch(inputs,ivec2(j+1,0),0);"
    " part+=unpack6(q.z)*texelFetch(inputs,ivec2(j+2,0),0);"
    " part+=unpack6(w)*texelFetch(inputs,ivec2(j+3,0),0);"
    " return dot(part,vec4(1)); }"
    "void main(){ int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y);"
    " int first=(y*64)%textureSize(inputs,0).x;"
    " uvec4 sub=texelFetch(codes,ivec2(x,y*13+12),0);"
    " float sum=0.;"
    " for(int i=0;i<4;i++){"
    "  int row=y*13+3*i, j=first+16*i;"
    "  uvec4 a=texelFetch(codes,ivec2(x,row),0);"
    "  uvec4 b=texelFetch(codes,ivec2(x,row+1),0);"
    "  uvec4 c=texelFetch(codes,ivec2(x,row+2),0);"
    "  vec4 s=vec4((uvec4(sub[i])>>uvec4(0,8,16,24))&255u)-128.;"
    "  vec4 p=vec4(group16(a.xyz,j),group16(uvec3(a.w,b.xy),j+4),"
    "      group16(uvec3(b.zw,c.x),j+8),group16(c.yzw,j+12));"
    "  sum+=dot(p,s);"
    " } result=sum*texelFetch(scales,ivec2(x,y),0).r; }";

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

bool gl_vector_init(struct graphics *g, int k, int rows, const uint32_t *packed, const uint16_t *scales,
                    bool q8) {
    if (!bind_gl(g))
        return false;
    g->depth = k;
    g->partial_width = q8 ? 64 : 256;
    g->groups = rows / 1024;
    g->vector_program = make_program(q8 ? q8_shader : vector_shader);
    g->reduce_program = make_program(reduce_shader);
    if (!g->vector_program || !g->reduce_program)
        return false;
    glUseProgram(g->vector_program);
    glUniform1i(glGetUniformLocation(g->vector_program, "codes"), 0);
    glUniform1i(glGetUniformLocation(g->vector_program, "inputs"), 1);
    glUseProgram(g->reduce_program);
    glUniform1i(glGetUniformLocation(g->reduce_program, "partials"), 2);
    glUniform1i(glGetUniformLocation(g->reduce_program, "count"), k / g->partial_width);
    glGenTextures(4, g->vector_tex);
    if (scales) {
        glUseProgram(g->vector_program);
        glUniform1i(glGetUniformLocation(g->vector_program, "scales"), 4);
        glGenTextures(1, &g->vector_tex[4]);
        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[4]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, 1024, g->groups * k / (q8 ? 32 : 256), 0, GL_RED,
                     GL_HALF_FLOAT, scales);
    }
    glGenFramebuffers(2, g->vector_fb);
    int heights[] = {q8 ? g->groups * k / 4 : g->groups * k / 256 * 13, 1, g->groups * k / g->partial_width,
                     g->groups};
    GLenum formats[] = {q8 ? GL_RGBA8I : GL_RGBA32UI, GL_RGBA32F, GL_R32F, GL_R32F};
    for (int i = 0; i < 4; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, g->vector_tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, formats[i], i == 1 ? k / 4 : 1024, heights[i], 0,
                     i == 0   ? GL_RGBA_INTEGER
                     : i == 1 ? GL_RGBA
                              : GL_RED,
                     i == 0 ? (q8 ? GL_BYTE : GL_UNSIGNED_INT) : GL_FLOAT, i == 0 ? packed : NULL);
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
    glViewport(0, 0, 1024, g->groups * g->depth / g->partial_width);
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

// Stage the selected queries and each KV head once. Keep the score matrix
// on device and reuse it for all four-channel value fragments.
static const char qk_shader[] =
    "#version 330 core\n"
    "uniform sampler2D q,k,mask; uniform float scale; uniform int heads,ratio,rows;"
    "out vec4 result;"
    "void main(){ int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y);"
    "int t=y/heads,h=y%heads; int m=textureSize(mask,0).x*4;"
    "int b=h/ratio*m+4*x; vec4 sum=vec4(0);"
    "for(int d=0;d<textureSize(q,0).x;d++){"
    "vec4 a=texelFetch(q,ivec2(d,h*rows+t),0);"
    "sum+=a*mat4(texelFetch(k,ivec2(d,b),0),texelFetch(k,ivec2(d,b+1),0),"
    "texelFetch(k,ivec2(d,b+2),0),texelFetch(k,ivec2(d,b+3),0));}"
    "result=sum*scale+texelFetch(mask,ivec2(x,t),0);}";
static const char stats_shader[] = "#version 330 core\n"
                                   "uniform sampler2D scores; out vec2 stats;"
                                   "void main(){int y=int(gl_FragCoord.y),n=textureSize(scores,0).x;"
                                   "vec4 mx=vec4(-3.402823e38);"
                                   "for(int j=0;j<n;j++)mx=max(mx,texelFetch(scores,ivec2(j,y),0));"
                                   "float p=max(max(mx.x,mx.y),max(mx.z,mx.w)); vec4 s=vec4(0);"
                                   "for(int j=0;j<n;j++)s+=exp(texelFetch(scores,ivec2(j,y),0)-p);"
                                   "stats=vec2(p,1./dot(s,vec4(1)));}";
static const char av_shader[] =
    "#version 330 core\n"
    "uniform sampler2D scores,stats,v; uniform int heads,ratio; out vec4 result;"
    "void main(){int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y), n=textureSize(scores,0).x;"
    "vec2 s=texelFetch(stats,ivec2(0,y),0).rg; int b=(y%heads)/ratio*n*4;"
    "vec4 acc=vec4(0); for(int j=0;j<n;j++){"
    "vec4 weights=exp(texelFetch(scores,ivec2(j,y),0)-s.x);"
    "int i=b+4*j; acc+=mat4(texelFetch(v,ivec2(x,i),0),texelFetch(v,ivec2(x,i+1),0),"
    "texelFetch(v,ivec2(x,i+2),0),texelFetch(v,ivec2(x,i+3),0))*weights;"
    "}result=acc*s.y;}";

bool gl_attn_submit(struct graphics *g, const struct ggml_tensor *t, int rows, int *keys) {
    if (!bind_gl(g))
        return false;
    const struct ggml_tensor *q = t->src[0], *k = t->src[1];
    int heads = q->ne[2], ratio = heads / k->ne[2], w = q->ne[0] / 4, n = k->ne[1], total = rows * heads;
    // Causal prefill often masks most of the KV cache for this query prefix.
    // Remove only complete groups of four that are -inf for every GPU row.
    int needed = 0;
    const ggml_fp16_t *mask = t->src[3]->data;
    for (int r = 0; r < rows; r++) {
        int end = n;
        while (end > needed && mask[r * n + end - 1] == 0xfc00u)
            --end;
        if (end > needed)
            needed = end;
    }
    if (!needed)
        return false;
    n = (needed + 3) & ~3;
    *keys = n;
    float scale;
    memcpy(&scale, t->op_params, sizeof(scale));
    if (!g->attention_fb) {
        glGenFramebuffers(1, &g->attention_fb);
        glGenTextures(7, g->atlas);
        const char *shaders[] = {qk_shader, stats_shader, av_shader};
        const char *names[] = {"q", "k", "v", "mask", "scores", "stats"};
        for (int i = 0; i < 3; i++) {
            GLuint p = g->attn[i] = make_program(shaders[i]);
            if (!p)
                return false;
            glUseProgram(p);
            for (int j = 0; j < 6; j++)
                glUniform1i(glGetUniformLocation(p, names[j]), j);
        }
    }
    int widths[] = {w, w, w, n / 4, n / 4, 1, w};
    int heights[] = {total, n * k->ne[2], n * k->ne[2], rows, total, total, total};
    for (int i = 0; i < 7; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, g->atlas[i]);
        if (g->aw[i] != widths[i] || g->ah[i] != heights[i]) {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            GLenum format = i == 5 ? GL_RG32F : i >= 1 && i <= 3 ? GL_RGBA16F : GL_RGBA32F;
            glTexImage2D(GL_TEXTURE_2D, 0, format, widths[i], heights[i], 0, GL_RGBA, GL_FLOAT, NULL);
            g->aw[i] = widths[i];
            g->ah[i] = heights[i];
        }
        if (i < 4) {
            const struct ggml_tensor *a = t->src[i];
            int nr = i == 0 || i == 3 ? rows : n;
            glPixelStorei(GL_UNPACK_ROW_LENGTH, a->nb[1] / (4 * a->nb[0]));
            for (int h = 0; h < a->ne[2]; h++)
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, h * nr, widths[i], nr, GL_RGBA,
                                i == 0 ? GL_FLOAT : GL_HALF_FLOAT, (const char *)a->data + h * a->nb[2]);
        }
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, g->attention_fb);
    for (int i = 0; i < 3; i++) {
        GLuint p = g->attn[i];
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "heads"), heads);
        glUniform1i(glGetUniformLocation(p, "ratio"), ratio);
        glUniform1i(glGetUniformLocation(p, "rows"), rows);
        glUniform1f(glGetUniformLocation(p, "scale"), scale);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g->atlas[i + 4], 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            return false;
        glViewport(0, 0, widths[i + 4], total);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glFlush();
    return !glGetError();
}

bool gl_attn_collect(struct graphics *g, float *out, int depth, int rows) {
    glReadPixels(0, 0, depth / 4, rows, GL_RGBA, GL_FLOAT, out);
    return !glGetError();
}

// One fragment per row. Match dot4's four lanes, keeping scale and
// minimum contributions separate until the final horizontal sums.
static const char q4_shader[] =
    "#version 330 core\n"
    "#ifdef GL_ARB_gpu_shader5\n"
    "#extension GL_ARB_gpu_shader5 : enable\n"
    "#define ORDERED precise\n"
    "#else\n#define ORDERED\n#endif\n"
    "uniform usampler2D weights; uniform sampler2D inputs; ORDERED out float result;"
    "vec4 bytes4(uint q){return vec4((uvec4(q)>>uvec4(0,8,16,24))&255u);}"
    "float reduce4(vec4 a){ORDERED float v=(a.x+a.z)+(a.y+a.w);return v;}"
    "void main(){int x=int(gl_FragCoord.x); ORDERED vec4 sums=vec4(0), offsets=vec4(0);"
    " for(int b=0;b<textureSize(inputs,0).y;b++){"
    "  uvec4 meta=texelFetch(weights,ivec2(x,b*10+8),0);"
    "  ORDERED vec2 d=uintBitsToFloat(texelFetch(weights,ivec2(x,b*10+9),0).xy)"
    "         *texelFetch(inputs,ivec2(66,b),0).x;"
    "  vec4 a=bytes4(meta.z)*texelFetch(inputs,ivec2(64,b),0);"
    "  vec4 c=bytes4(meta.w)*texelFetch(inputs,ivec2(65,b),0);"
    "  offsets+=vec4(a.x+a.y,a.z+a.w,c.x+c.y,c.z+c.w)*d.y;"
    "  vec4 total=vec4(0);"
    "  for(int g=0;g<4;g++){vec4 lo=vec4(0),hi=vec4(0);"
    "   for(int h=0;h<2;h++){"
    "    uvec4 q=texelFetch(weights,ivec2(x,b*10+g*2+h),0);"
    "    for(int j=0;j<4;j++){int i=16*g+4*h+j;"
    "     lo[j]+=dot(bytes4(q[j]&0x0f0f0f0fu),texelFetch(inputs,ivec2(i,b),0));"
    "     hi[j]+=dot(bytes4((q[j]>>4)&0x0f0f0f0fu),texelFetch(inputs,ivec2(i+8,b),0));"
    "    }"
    "   }"
    "   uint s=meta[g/2]>>((g%2)*16);"
    "   total+=lo*float(s&63u)+hi*float((s>>8)&63u);"
    "  } sums+=total*d.x;"
    " } result=reduce4(sums)-reduce4(offsets);}";

// Transpose packed code lanes once, expanding only the scale metadata.
static bool q4_upload(const uint8_t *w, const uint8_t *second, int blocks, int rows) {
    size_t count = (size_t)blocks * rows;
    uint8_t *buf = calloc(count, 160);
    if (!buf)
        return false;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < blocks; b++, w += 144) {
            if (second && r == rows / 2 && !b)
                w = second;
            uint8_t *p = buf + (b * 10 * rows + r) * 16;
            for (int j = 0; j < 8; j++)
                memcpy(p + j * rows * 16, w + 16 + j * 16, 16);
            p += 8 * rows * 16;
            const uint8_t *m = w + 4;
            for (int i = 0; i < 4; i++) {
                p[i] = m[i] & 63;
                p[i + 4] = (m[i + 8] & 15) | ((m[i] >> 6) << 4);
                p[i + 8] = m[i + 4] & 63;
                p[i + 12] = (m[i + 8] >> 4) | ((m[i + 4] >> 6) << 4);
            }
            ggml_fp16_t half[2];
            memcpy(half, w, 4);
            float factors[] = {ggml_fp16_to_fp32(half[0]), ggml_fp16_to_fp32(half[1])};
            memcpy(p + rows * 16, factors, 8);
        }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, rows, blocks * 10, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT, buf);
    free(buf);
    return !glGetError();
}

bool gl_q4_submit(struct graphics *g, unsigned *tex, const uint8_t *w, const uint8_t *second,
                  const float *input, int blocks, int rows) {
    if (!bind_gl(g))
        return false;
    if (!g->q4_program) {
        g->q4_program = make_program(q4_shader);
        if (!g->q4_program)
            return false;
        glUseProgram(g->q4_program);
        glUniform1i(glGetUniformLocation(g->q4_program, "weights"), 0);
        glUniform1i(glGetUniformLocation(g->q4_program, "inputs"), 1);
        glGenFramebuffers(1, &g->q4_fb);
        glGenTextures(1, &g->q4_out);
        glGenBuffers(1, &g->q4_pbo);
    }
    glUseProgram(g->q4_program);
    glActiveTexture(GL_TEXTURE0);
    if (!*tex) {
        glGenTextures(1, tex);
        glBindTexture(GL_TEXTURE_2D, *tex);
        if (!q4_upload(w, second, blocks, rows))
            return false;
    } else
        glBindTexture(GL_TEXTURE_2D, *tex);
    texture(g, 1, 67, blocks, input);
    glBindFramebuffer(GL_FRAMEBUFFER, g->q4_fb);
    if (g->q4_rows != rows) {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, g->q4_out);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, rows, 1, 0, GL_RED, GL_FLOAT, NULL);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g->q4_out, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            return false;
        glBindBuffer(GL_PIXEL_PACK_BUFFER, g->q4_pbo);
        glBufferData(GL_PIXEL_PACK_BUFFER, rows * sizeof(float), NULL, GL_STREAM_READ);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        g->q4_rows = rows;
    }
    glViewport(0, 0, rows, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, g->q4_pbo);
    glReadPixels(0, 0, rows, 1, GL_RED, GL_FLOAT, NULL);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glFlush();
    return !glGetError();
}

bool gl_q4_collect(struct graphics *g, float *out, int rows) {
    glBindBuffer(GL_PIXEL_PACK_BUFFER, g->q4_pbo);
    const float *p = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, rows * sizeof(float), GL_MAP_READ_BIT);
    if (p)
        memcpy(out, p, rows * sizeof(float));
    bool ok = p && glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    if (!ok || glGetError())
        return false;
    for (int r = 0; r < rows; r++)
        if (!isfinite(out[r]))
            return false;
    return true;
}
