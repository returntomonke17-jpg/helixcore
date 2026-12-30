"""OpenGL 3.3 tensor operations using offscreen rasterization and float textures."""
import sys

import numpy as np

VERTEX = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2.0*p-1.0, 0.0, 1.0);
}
"""

HEADER = """#version 330 core
uniform sampler2D a, b, c;
uniform isampler2D packed_w;
uniform int offset, mode;
uniform float epsilon;
out float result;
#define readAt(t,x,y) texelFetch(t,ivec2(x,y),0).r
void main() {
    int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    int n = textureSize(a, 0).x;
"""

SHADERS = {
    "linear": """
        float sum = 0.0;
        for (int j=0; j<n; ++j) sum += readAt(a,j,y-offset)*readAt(b,x,j);
        if ((mode & 1) != 0) sum += readAt(c,x,0);
        result = (mode & 2) != 0 ? max(sum,0.0) : sum;
    """,
    "int8": """
        float sum = 0.0;
        for (int j=0; j<n; ++j) sum += readAt(a,j,y)*float(readAt(packed_w,x,j));
        result = sum*readAt(c,x,0);
    """,
    "map": """
        float u = readAt(a,x,y), v = readAt(b,x,y % textureSize(b,0).y);
        result = mode == 0 ? u+v : mode == 1 ? u*v : max(u,0.0);
    """,
    "scores": """
        float sum = 0.0;
        for (int j=0; j<n; ++j) sum += readAt(a,j,y+offset)*readAt(b,j,x);
        result = sum*inversesqrt(float(n));
    """,
    "peak": """
        float p = readAt(a,0,y);
        for (int j=1; j<n; ++j) p = max(p, readAt(a,j,y));
        result = p;
    """,
    "exp": "result = exp(readAt(a,x,y)-readAt(b,0,y));",
    "sum": """
        float s = 0.0;
        for (int j=0; j<n; ++j) {
            float v = readAt(a,j,y);
            s += mode == 0 ? v : v*v;
        }
        result = s;
    """,
    "divide": "result = readAt(a,x,y)/readAt(b,0,y);",
    "rms": "result = readAt(a,x,y)*inversesqrt(readAt(b,0,y)/float(n)+epsilon);",
}


class Graphics:
    def __init__(self, index):
        import moderngl as gl

        if index < 0 or (index and not sys.platform.startswith("linux")):
            raise ValueError("invalid OpenGL device index")
        options = dict(backend="egl", device_index=index) if sys.platform.startswith("linux") else {}
        self.ctx = gl.create_standalone_context(require=330, **options)
        self.ctx.gc_mode = "context_gc"
        info = self.ctx.info
        renderer = info["GL_RENDERER"]
        if any(s in renderer.lower() for s in ("llvmpipe", "softpipe", "swrast", "swiftshader",
                                               "software", "gdi generic", "lavapipe")):
            raise RuntimeError(f"refusing software renderer {renderer}")
        self.name = f"{renderer} / {info['GL_VERSION']}"
        self.limit = min(info["GL_MAX_TEXTURE_SIZE"], *info["GL_MAX_VIEWPORT_DIMS"])
        self.programs = {}
        for name, body in SHADERS.items():
            self._build(name, body)

    def _build(self, name, body):
        program = self.ctx.program(vertex_shader=VERTEX, fragment_shader=HEADER + body + "}")
        self.programs[name] = (program, self.ctx.vertex_array(program, []))

    def compile_map(self, expression):
        # Use a separate key space so custom operators cannot replace built-ins.
        key = ("custom", expression)
        if key not in self.programs:
            with self.ctx:
                self._build(key, f"result = {expression};")
        return key

    def _texture(self, shape, data=None, dtype="f4"):
        if max(shape) > self.limit:
            raise ValueError(f"matrix {shape} exceeds OpenGL texture dimension {self.limit}")
        tex = self.ctx.texture(shape[::-1], 1, data=data, dtype=dtype, alignment=1)
        tex.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        return tex

    def upload(self, a):
        with self.ctx:
            self.ctx.gc()
            return self._texture(a.shape, np.ascontiguousarray(a), "i1" if a.dtype == np.int8 else "f4")

    def download(self, tex):
        with self.ctx:
            return np.frombuffer(tex.read(), np.float32).reshape(tex.size[::-1]).copy()

    def finish(self):
        with self.ctx:
            self.ctx.finish()
            self.ctx.gc()

    def _draw(self, name, shape, *inputs, mode=0, offset=0, epsilon=0., dest=None):
        program, vao = self.programs[name]
        out = self._texture(shape) if dest is None else dest
        fb = self.ctx.framebuffer([out])
        try:
            fb.use()
            self.ctx.viewport = (0, offset if dest is not None else 0, shape[1], shape[0])
            for unit, tex in enumerate(inputs):
                key = "packed_w" if name == "int8" and unit == 1 else "abc"[unit]
                if key in program:
                    tex.use(unit)
                    program[key].value = unit
            if isinstance(name, tuple) and any(k in program for k in "abc"[len(inputs):]):
                raise ValueError("missing input for GLSL expression")
            for key, val in (("mode", mode), ("offset", offset), ("epsilon", epsilon)):
                if key in program:
                    program[key].value = val
            vao.render(vertices=3)
        finally:
            del fb
        return out

    def _softmax(self, a, shape):
        col = (shape[0], 1)
        peak = self._draw("peak", col, a)
        numer = self._draw("exp", shape, a, peak)
        denom = self._draw("sum", col, numer)
        return self._draw("divide", shape, numer, denom)

    def run(self, name, shape, *inputs, **kwargs):
        with self.ctx:
            self.ctx.gc()
            if name == "softmax":
                return self._softmax(inputs[0], shape)
            if name == "rms":
                sums = self._draw("sum", (shape[0], 1), inputs[0], mode=1)
                return self._draw("rms", shape, inputs[0], sums, **kwargs)
            if name == "attention":
                q, k, v = inputs
                out = self._texture(shape)
                for start in range(0, shape[0], 128):
                    rows = min(shape[0]-start, 128)
                    tile = (rows, k.height)
                    scores = self._draw("scores", tile, q, k, offset=start)
                    probs = self._softmax(scores, tile)
                    self._draw("linear", (rows, shape[1]), probs, v, probs, offset=start, dest=out)
                    del scores, probs
                    self.ctx.gc()
                return out
            return self._draw(name, shape, *inputs, **kwargs)
