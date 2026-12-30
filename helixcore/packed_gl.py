"""Reusable RGBA32F attention pipeline for 64-wide heads on desktop GL."""
import ctypes
import sys

import numpy as np

from .gl import VERTEX

_HEADER = """#version 330 core
uniform sampler2D a, b, c, d;
uniform int base;
out vec4 result;
#define load(t,x,y) texelFetch(t,ivec2(x,y),0)
float peak(vec4 v) { return max(max(v.x,v.y),max(v.z,v.w)); }
void main() {
    int x=int(gl_FragCoord.x), y=int(gl_FragCoord.y);
"""

# The matrix passes emit a 4x4 tile across four render targets. Pass 5
# interleaves their rows. Passes 1-3 reduce softmax in groups of 64 keys.
_PASSES = (
    """
    vec4 s0=vec4(0), s1=vec4(0), s2=vec4(0), s3=vec4(0);
    y+=base;
    for (int j=0;j<16;++j) {
        mat4 m=mat4(load(b,j,4*x),load(b,j,4*x+1),load(b,j,4*x+2),load(b,j,4*x+3));
        s0+=load(a,j,4*y)*m;
        s1+=load(a,j,4*y+1)*m;
        s2+=load(a,j,4*y+2)*m;
        s3+=load(a,j,4*y+3)*m;
    }
    r0=s0*0.125; r1=s1*0.125; r2=s2*0.125; r3=s3*0.125;
    """,
    """
    float p=peak(load(a,16*x,y));
    for (int j=1;j<16;++j) p=max(p,peak(load(a,16*x+j,y)));
    vec4 s=vec4(0);
    for (int j=0;j<16;++j) s+=exp(load(a,16*x+j,y)-p);
    result=vec4(p,dot(s,vec4(1)),0,0);
    """,
    """
    int n=textureSize(a,0).x;
    float p=load(a,0,y).r;
    for (int j=1;j<n;++j) p=max(p,load(a,j,y).r);
    float sum=0;
    for (int j=0;j<n;++j) {
        vec2 pair=load(a,j,y).rg;
        sum+=pair.y*exp(pair.x-p);
    }
    result=vec4(p,1.0/sum,0,0);
    """,
    """
    vec2 stats=load(b,0,y).rg;
    result=exp(load(a,x,y)-stats.x)*stats.y;
    """,
    """
    int n=textureSize(a,0).x;
    vec4 s0=vec4(0), s1=vec4(0), s2=vec4(0), s3=vec4(0);
    for (int j=0;j<n;++j) {
        mat4 m=mat4(load(b,x,4*j),load(b,x,4*j+1),load(b,x,4*j+2),load(b,x,4*j+3));
        s0+=m*load(a,j,4*y);
        s1+=m*load(a,j,4*y+1);
        s2+=m*load(a,j,4*y+2);
        s3+=m*load(a,j,4*y+3);
    }
    r0=s0; r1=s1; r2=s2; r3=s3;
    """,
    """
    y-=base;
    int z=y/4;
    result=(y%4==0) ? load(a,x,z) : (y%4==1) ? load(b,x,z) :
           (y%4==2) ? load(c,x,z) : load(d,x,z);
    """,
)


def _flush():
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
    elif sys.platform == "win32":
        lib = ctypes.WinDLL("opengl32.dll")
    else:
        lib = ctypes.CDLL("libGL.so.1")
    fn = lib.glFlush
    fn.argtypes = []
    fn.restype = None
    return fn


class PackedAttention:
    def __init__(self, gl, rows, keys):
        self.ctx = ctx = gl.ctx
        self.flush = _flush()
        self.passes = []
        # At most two million score entries per scratch texture. The first
        # and final passes offset into full input and output textures.
        self.tile = min(rows, (2097152 // keys) // 4 * 4)

        def texture(width, height):
            t = ctx.texture((width, height), 4, dtype="f4")
            t.filter = (ctx.NEAREST, ctx.NEAREST)
            return t

        def stage(i, width, *inputs, final=False):
            multi = i in (0, 4)
            header = _HEADER
            if multi:
                decl = "".join(f"layout(location={j}) out vec4 r{j};" for j in range(4))
                header = header.replace("out vec4 result;", decl)
            source = header + _PASSES[i] + "}"
            program = ctx.program(vertex_shader=VERTEX, fragment_shader=source)
            for unit in range(len(inputs)):
                program["abcd"[unit]].value = unit
            height = rows if final else self.tile
            out = [texture(width, height//4) for _ in range(4)] if multi else [texture(width, height)]
            fb = ctx.framebuffer(out)
            vao = ctx.vertex_array(program, [])
            self.passes.append((fb, vao, inputs, multi, final))
            return out if multi else out[0]

        with ctx:
            ctx.gc()
            self.q = texture(16, rows)
            self.k = texture(16, keys)
            self.v = texture(16, keys)
            scores = stage(5, keys//4, *stage(0, keys//4, self.q, self.k))
            groups = stage(1, keys//64, scores)
            stats = stage(2, 1, groups)
            probs = stage(3, keys//4, scores, stats)
            self.out = stage(5, 16, *stage(4, 16, probs, self.v), final=True)

    def submit(self, q, k, v):
        with self.ctx:
            for tex, a in ((self.q, q), (self.k, k), (self.v, v)):
                tex.write(np.ascontiguousarray(a))
            for start in range(0, len(q), self.tile):
                rows = min(self.tile, len(q)-start)
                for fb, vao, inputs, multi, final in self.passes:
                    fb.use()
                    fb.viewport = (0, start if final else 0, fb.width, rows//4 if multi else rows)
                    if "base" in vao.program:
                        vao.program["base"].value = start//4 if multi else start if final else 0
                    for unit, tex in enumerate(inputs):
                        tex.use(unit)
                    vao.render(vertices=3)
            self.flush()

    def read(self, out):
        with self.ctx:
            self.out.read_into(out)
