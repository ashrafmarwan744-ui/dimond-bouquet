import os
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import streamlit as st

st.set_page_config(page_title="3D Diamond Bouquet", page_icon="🌷", layout="centered")
st.title("3D Diamond Bouquet")
st.caption("Interactive 3D voxel tulip bouquet animation")

with st.sidebar:
    st.header("Controls")
    marker_size = st.slider("Diamond / pixel size", 12, 48, 26)
    frames = st.slider("Animation frames", 24, 80, 45, step=5)
    fps = st.slider("FPS", 8, 24, 14)
    petal_color = st.color_picker("Petal accent", "#EB6685")
    bg_color = st.color_picker("Background", "#050505")

def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)])

def mix(c1, c2, t):
    t = np.clip(t, 0.0, 1.0)[..., None]
    return c1 * (1.0 - t) + c2 * t

def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

@st.cache_data(show_spinner="Rendering 3D animation...")
def render_bouquet_gif(marker_size, frames, fps, petal_hex, bg_hex):
    rng = np.random.default_rng(42)

    stem_dark = np.array([0.10, 0.25, 0.12])
    stem_light = np.array([0.28, 0.52, 0.24])
    wrap_dark = np.array([0.46, 0.31, 0.22])
    wrap_light = np.array([0.78, 0.58, 0.45])
    ribbon_dark = np.array([0.55, 0.20, 0.25])
    ribbon_light = np.array([0.92, 0.45, 0.52])

    petal_pink = hex_to_rgb(petal_hex)
    petal_deep = petal_pink * 0.65
    petal_pale = np.clip(petal_pink * 0.55 + 0.45, 0.0, 1.0)
    petal_base = np.array([0.95, 0.88, 0.72])

    points, colors, layers = [], [], []

    def add_points(xyz, rgb, layer_id):
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
        rgb_arr = np.asarray(rgb, dtype=float)
        if rgb_arr.ndim == 1:
            cols = np.repeat(rgb_arr[None, :], len(pts), axis=0)
        else:
            cols = rgb_arr.reshape(-1, 3)
            if len(cols) == 1 and len(pts) > 1:
                cols = np.repeat(cols, len(pts), axis=0)
        points.append(pts)
        colors.append(cols)
        layers.append(np.full(len(pts), layer_id, dtype=float))

    u = np.linspace(0, 2 * np.pi, 55)
    v = np.linspace(0.0, 1.0, 32)
    U, V = np.meshgrid(u, v)
    r_wrap = 0.22 + 0.85 * (V ** 1.15) + 0.07 * np.sin(5 * U) * (V ** 1.5)
    z_wrap = -1.6 + 2.55 * V + 0.12 * np.cos(3 * U) * V
    c_wrap = mix(wrap_dark, wrap_light, (0.5 + 0.5 * np.sin(U - 0.6)) * 0.7 + 0.3 * V)
    add_points(np.stack([r_wrap * np.cos(U), r_wrap * np.sin(U), z_wrap], axis=-1), c_wrap, 0.0)

    u_r = np.linspace(0, 2 * np.pi, 50)
    v_r = np.linspace(-0.08, 0.08, 8)
    UR, VR = np.meshgrid(u_r, v_r)
    r_rib = 0.45 + 0.02 * np.cos(4 * UR)
    c_rib = mix(ribbon_dark, ribbon_light, 0.5 + 0.5 * np.cos(UR + 0.5))
    add_points(np.stack([r_rib * np.cos(UR), r_rib * np.sin(UR), -0.85 + VR], axis=-1), c_rib, 1.0)

    for side in [-1, 1]:
        t = np.linspace(0, np.pi, 22)
        s = np.linspace(-0.04, 0.04, 5)
        T, S = np.meshgrid(t, s)
        bx = side * (0.28 * np.sin(T))
        by = 0.48 + 0.12 * np.sin(T)
        bz = -0.85 + 0.14 * np.sin(2 * T) + S
        add_points(np.stack([bx, by, bz], axis=-1), mix(ribbon_dark, ribbon_light, np.sin(T)), 1.2)

    def build_tulip(center, tilt_x, tilt_y, scale=0.35, layer_id=2.0):
        s = np.linspace(0.0, 1.0, 12)[:, None]
        u_p = np.linspace(-1.0, 1.0, 9)[None, :]
        outline = (np.sin(np.pi * (0.18 + 0.78 * s)) ** 0.72) * (1.0 - 0.15 * s**2)

        cx, sx = np.cos(tilt_x), np.sin(tilt_x)
        cy, sy = np.cos(tilt_y), np.sin(tilt_y)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rot = ry @ rx

        st_z = np.linspace(-1.1, 0.0, 12)
        stem_world = np.stack([np.zeros_like(st_z), np.zeros_like(st_z), st_z], axis=-1) @ rot.T + center
        add_points(stem_world, mix(stem_dark, stem_light, np.linspace(0.2, 0.9, st_z.size)), layer_id - 0.4)

        for petal in range(6):
            is_outer = (petal % 2 == 0)
            angle = petal * (np.pi / 3.0) + rng.uniform(-0.08, 0.08)
            flare = 0.22 if is_outer else 0.12
            r = scale * (0.48 * outline + flare * (s ** 2.1))
            width = scale * 0.42 * outline * u_p
            cup = scale * 0.08 * (u_p ** 2)
            px = (r - cup) * np.cos(angle) - width * np.sin(angle)
            py = (r - cup) * np.sin(angle) + width * np.cos(angle)
            height = np.broadcast_to(scale * 1.15 * s, px.shape)
            world_pts = np.stack([px, py, height], axis=-1) @ rot.T + center

            border = np.abs(u_p)
            heart = np.exp(-((s - 0.35) / 0.28) ** 2) * (1.0 - border)
            col = mix(petal_pink, petal_pale, smoothstep(0.55, 0.95, s) * 0.6 + 0.4 * border)
            col = mix(col, petal_deep, np.clip(0.65 * heart, 0, 1))
            col = mix(col, petal_base, smoothstep(0.18, 0.0, s) * 0.7)
            col = np.broadcast_to(col, world_pts.shape)
            add_points(world_pts, col, layer_id)

    tulip_positions = [
        (0.0, 0.0, 0.95, 0.0, 0.0, 0.38),
        (0.32, 0.12, 0.90, -0.15, 0.25, 0.36),
        (-0.32, 0.10, 0.92, -0.12, -0.28, 0.36),
        (0.16, -0.30, 0.88, 0.25, 0.15, 0.35),
        (-0.18, -0.28, 0.89, 0.24, -0.18, 0.35),
        (0.0, 0.34, 0.86, -0.28, 0.0, 0.35),
        (0.58, -0.12, 0.78, 0.10, 0.48, 0.34),
        (-0.56, -0.10, 0.79, 0.08, -0.45, 0.34),
        (0.45, 0.42, 0.76, -0.35, 0.38, 0.34),
        (-0.44, 0.44, 0.77, -0.36, -0.35, 0.34),
        (0.35, -0.52, 0.74, 0.44, 0.28, 0.34),
        (-0.35, -0.50, 0.75, 0.42, -0.28, 0.34),
        (0.66, 0.22, 0.72, -0.20, 0.55, 0.33),
        (-0.65, 0.24, 0.73, -0.20, -0.52, 0.33),
        (0.0, -0.60, 0.72, 0.48, 0.0, 0.33),
    ]
    for idx, (x, y, z, tx, ty, sc) in enumerate(tulip_positions):
        build_tulip(np.array([x, y, z]), tx, ty, scale=sc, layer_id=2.0 + idx * 0.15)

    pts = np.vstack(points)
    cols = np.vstack(colors)
    lay = np.concatenate(layers)
    order = np.argsort(lay + rng.uniform(0, 0.08, size=lay.shape))
    pts, cols = pts[order], cols[order]

    total_pts = len(pts)

    fig = plt.figure(figsize=(6.0, 7.5), facecolor=bg_hex)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg_hex)

    def update(frame):
        ax.cla()
        ax.set_facecolor(bg_hex)
        ax.set_axis_off()
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_zlim(-1.7, 1.65)
        progress = min(1.0, (frame + 1) / max(1, int(frames * 0.8)))
        n = max(1, int(total_pts * progress))
        ax.scatter(
            pts[:n, 0], pts[:n, 1], pts[:n, 2],
            c=cols[:n], marker="s", s=marker_size,
            depthshade=True, linewidths=0, edgecolors="none"
        )
        ax.view_init(elev=16, azim=-75 + frame * 1.4)
        return ()

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)

    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        ani.save(tmp_path, writer=PillowWriter(fps=fps), dpi=110)
        plt.close(fig)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

gif_bytes = render_bouquet_gif(marker_size, frames, fps, petal_color, bg_color)
st.image(gif_bytes, width="stretch")
st.download_button("Download GIF", data=gif_bytes, file_name="diamond_bouquet.gif", mime="image/gif")
