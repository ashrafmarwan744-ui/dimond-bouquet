import os
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import streamlit as st

st.set_page_config(page_title="3D Diamond Bouquet", page_icon="🌷", layout="centered")
st.title("3D Diamond Bouquet")
st.caption("3D diamond-voxel tulip bouquet with intro light flare")

with st.sidebar:
    st.header("Controls")
    marker_size = st.slider("Diamond / pixel size", 8, 30, 14)
    frames = st.slider("Animation frames", 36, 90, 60, step=6)
    fps = st.slider("FPS", 10, 24, 16)
    petal_color = st.color_picker("Petal accent", "#EB5E82")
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

@st.cache_data(show_spinner="Rendering glowing 3D bouquet...")
def render_bouquet_gif(marker_size, frames, fps, petal_hex, bg_hex):
    rng = np.random.default_rng(42)

    stem_dark = np.array([0.06, 0.20, 0.09])
    stem_light = np.array([0.24, 0.54, 0.22])
    wrap_dark = np.array([0.34, 0.21, 0.14])
    wrap_light = np.array([0.78, 0.56, 0.39])
    ribbon_dark = np.array([0.52, 0.14, 0.24])
    ribbon_light = np.array([0.98, 0.48, 0.62])

    petal_main = hex_to_rgb(petal_hex)
    petal_deep = np.clip(petal_main * 0.45, 0.0, 1.0)
    petal_tip = np.clip(petal_main * 0.62 + 0.38, 0.0, 1.0)
    petal_base = np.array([0.95, 0.86, 0.74])

    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir /= np.linalg.norm(light_dir)

    points, colors, layers, normals = [], [], [], []

    def add_points(xyz, rgb, layer_id, nrm=None):
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
        rgb_arr = np.asarray(rgb, dtype=float)
        if rgb_arr.ndim == 1:
            cols = np.repeat(rgb_arr[None, :], len(pts), axis=0)
        else:
            cols = rgb_arr.reshape(-1, 3)
            if len(cols) == 1 and len(pts) > 1:
                cols = np.repeat(cols, len(pts), axis=0)

        if nrm is None:
            rad = pts - np.array([0.0, 0.0, 0.2])
            norms = np.linalg.norm(rad, axis=1, keepdims=True) + 1e-8
            nrm_arr = rad / norms
        else:
            nrm_arr = np.asarray(nrm, dtype=float).reshape(-1, 3)
            if len(nrm_arr) == 1 and len(pts) > 1:
                nrm_arr = np.repeat(nrm_arr, len(pts), axis=0)

        ndotl = np.clip(nrm_arr @ light_dir, -0.2, 1.0)
        shade = 0.62 + 0.48 * ((ndotl + 0.2) / 1.2)
        cols = np.clip(cols * shade[:, None], 0.0, 1.0)

        points.append(pts)
        colors.append(cols)
        layers.append(np.full(len(pts), layer_id, dtype=float))
        normals.append(nrm_arr)

    u = np.linspace(0, 2 * np.pi, 64)
    v = np.linspace(0.0, 1.0, 38)
    U, V = np.meshgrid(u, v)
    r_wrap = 0.19 + 0.84 * (V ** 1.12) + 0.04 * np.sin(6 * U) * (V ** 1.4)
    z_wrap = -1.78 + 2.10 * V + 0.07 * np.cos(3 * U) * V
    wx, wy = r_wrap * np.cos(U), r_wrap * np.sin(U)
    c_wrap = mix(wrap_dark, wrap_light, (0.5 + 0.5 * np.sin(U - 0.7)) * 0.75 + 0.25 * V)
    w_nrm = np.stack([np.cos(U), np.sin(U), np.full_like(U, -0.35)], axis=-1)
    add_points(np.stack([wx, wy, z_wrap], axis=-1), c_wrap, 0.0, w_nrm)

    u_r = np.linspace(0, 2 * np.pi, 56)
    v_r = np.linspace(-0.07, 0.07, 7)
    UR, VR = np.meshgrid(u_r, v_r)
    r_rib = 0.43 + 0.015 * np.cos(4 * UR)
    c_rib = mix(ribbon_dark, ribbon_light, 0.5 + 0.5 * np.cos(UR + 0.4))
    add_points(np.stack([r_rib * np.cos(UR), r_rib * np.sin(UR), -1.08 + VR], axis=-1), c_rib, 1.0)

    for side in [-1, 1]:
        t = np.linspace(0, np.pi, 22)
        s = np.linspace(-0.035, 0.035, 5)
        T, S = np.meshgrid(t, s)
        bx = side * (0.25 * np.sin(T))
        by = 0.45 + 0.10 * np.sin(T)
        bz = -1.08 + 0.12 * np.sin(2 * T) + S
        add_points(np.stack([bx, by, bz], axis=-1), mix(ribbon_dark, ribbon_light, np.sin(T)), 1.2)

    def build_tulip(center, tilt_x, tilt_y, scale=0.42, layer_id=2.0):
        s = np.linspace(0.0, 1.0, 14)[:, None]
        u_p = np.linspace(-1.0, 1.0, 10)[None, :]
        cup_profile = np.sin(np.pi * (0.12 + 0.80 * s)) ** 0.85

        cx, sx = np.cos(tilt_x), np.sin(tilt_x)
        cy, sy = np.cos(tilt_y), np.sin(tilt_y)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rot = ry @ rx

        st_z = np.linspace(-1.35, 0.05, 14)
        stem_world = np.stack([np.zeros_like(st_z), np.zeros_like(st_z), st_z], axis=-1) @ rot.T + center
        add_points(stem_world, mix(stem_dark, stem_light, np.linspace(0.15, 0.95, st_z.size)), layer_id - 0.5)

        for petal in range(6):
            is_outer = (petal % 2 == 0)
            angle = petal * (np.pi / 3.0) + (0.0 if is_outer else 0.16)
            flare = 0.36 if is_outer else 0.15
            r = scale * (0.22 + 0.42 * cup_profile + flare * (s ** 1.85))
            width = scale * 0.45 * cup_profile * u_p
            curve_in = scale * 0.11 * (u_p ** 2) * (1.0 - 0.4 * s)
            px = (r - curve_in) * np.cos(angle) - width * np.sin(angle)
            py = (r - curve_in) * np.sin(angle) + width * np.cos(angle)
            height = np.broadcast_to(scale * (1.32 * s - 0.13 * (u_p ** 2)), px.shape)
            local_pts = np.stack([px, py, height], axis=-1)
            world_pts = local_pts @ rot.T + center

            local_nrm = np.stack([
                np.full_like(px, np.cos(angle) * 0.6),
                np.full_like(px, np.sin(angle) * 0.6),
                np.full_like(px, 0.55),
            ], axis=-1)
            world_nrm = local_nrm @ rot.T

            edge = np.abs(u_p)
            crease = np.exp(-((s - 0.45) / 0.24) ** 2) * (1.0 - edge)
            col = mix(petal_main, petal_tip, smoothstep(0.62, 1.0, s) * 0.5 + 0.25 * edge)
            col = mix(col, petal_deep, np.clip(0.58 * crease + (0.0 if is_outer else 0.24) * (1.0 - s), 0, 1))
            col = mix(col, petal_base, smoothstep(0.12, 0.0, s) * 0.42)
            col = np.broadcast_to(col, world_pts.shape)
            add_points(world_pts, col, layer_id, world_nrm)

    tulip_positions = [
        (0.00,  0.00, 1.05,  0.00,  0.00, 0.44),
        (0.36,  0.14, 0.98, -0.14,  0.24, 0.42),
        (-0.36, 0.12, 1.00, -0.12, -0.26, 0.42),
        (0.18, -0.34, 0.96,  0.24,  0.14, 0.41),
        (-0.20, -0.32, 0.97, 0.22, -0.16, 0.41),
        (0.00,  0.38, 0.94, -0.26,  0.00, 0.41),
        (0.64, -0.12, 0.84,  0.10,  0.48, 0.39),
        (-0.62, -0.10, 0.85, 0.08, -0.46, 0.39),
        (0.48,  0.46, 0.82, -0.34,  0.38, 0.39),
        (-0.48, 0.46, 0.83, -0.34, -0.36, 0.39),
        (0.38, -0.56, 0.80,  0.44,  0.28, 0.38),
        (-0.38, -0.54, 0.81, 0.42, -0.28, 0.38),
        (0.72,  0.24, 0.78, -0.20,  0.54, 0.38),
        (-0.70, 0.24, 0.79, -0.20, -0.52, 0.38),
        (0.00, -0.64, 0.78,  0.48,  0.00, 0.38),
    ]
    for idx, (x, y, z, tx, ty, sc) in enumerate(tulip_positions):
        build_tulip(np.array([x, y, z]), tx, ty, scale=sc, layer_id=2.0 + idx * 0.15)

    pts = np.vstack(points)
    cols = np.vstack(colors)
    lay = np.concatenate(layers)
    order = np.argsort(lay + rng.uniform(0, 0.08, size=lay.shape))
    pts, cols = pts[order], cols[order]
    total_pts = len(pts)

    halo_idx = rng.choice(total_pts, size=min(650, total_pts), replace=False)
    halo_pts = pts[halo_idx]
    halo_cols = np.clip(petal_main * 0.85 + 0.15, 0.0, 1.0)

    fig = plt.figure(figsize=(6.0, 7.5), facecolor=bg_hex)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg_hex)

    intro_frames = max(6, int(frames * 0.22))

    def update(frame):
        ax.cla()
        ax.set_facecolor(bg_hex)
        ax.set_axis_off()
        ax.set_xlim(-1.38, 1.38)
        ax.set_ylim(-1.38, 1.38)
        ax.set_zlim(-1.90, 2.15)

        if frame < intro_frames:
            t_flare = (frame + 1) / intro_frames
            flare_alpha = 0.28 * np.sin(np.pi * t_flare)
            flare_size = marker_size * (4.0 + 9.0 * t_flare)
            ax.scatter(
                halo_pts[:, 0], halo_pts[:, 1], halo_pts[:, 2],
                c=[halo_cols], marker="o", s=flare_size,
                alpha=flare_alpha, linewidths=0, edgecolors="none"
            )
            n = max(1, int(total_pts * 0.06 * t_flare))
        else:
            progress = (frame - intro_frames + 1) / max(1, frames - intro_frames)
            n = max(1, int(total_pts * min(1.0, progress * 1.08)))
            glow_alpha = 0.14 * (1.0 - 0.5 * progress)
            ax.scatter(
                halo_pts[:, 0], halo_pts[:, 1], halo_pts[:, 2],
                c=[halo_cols], marker="o", s=marker_size * 5.5,
                alpha=glow_alpha, linewidths=0, edgecolors="none"
            )

        ax.scatter(
            pts[:n, 0], pts[:n, 1], pts[:n, 2],
            c=cols[:n], marker="s", s=marker_size,
            depthshade=True, linewidths=0, edgecolors="none"
        )
        ax.view_init(elev=22, azim=-75 + frame * 1.3)
        return ()

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)

    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        ani.save(tmp_path, writer=PillowWriter(fps=fps), dpi=115)
        plt.close(fig)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

gif_bytes = render_bouquet_gif(marker_size, frames, fps, petal_color, bg_color)
st.image(gif_bytes, width="stretch")
st.download_button("Download GIF", data=gif_bytes, file_name="diamond_bouquet.gif", mime="image/gif")
