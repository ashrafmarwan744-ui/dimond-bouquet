import os
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image, ImageDraw, ImageFont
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
    bg_color = st.color_picker("Background", "#2B141E")
    st.divider()
    bg_text = st.text_input("Background word", value="Alf salama ya lilooo😍")
    text_color = st.color_picker("Text color", "#FCEEF2")
    text_size = st.slider("Text size", 18, 64, 28)


def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def mix(c1, c2, t):
    t = np.clip(t, 0.0, 1.0)[..., None]
    return c1 * (1.0 - t) + c2 * t


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_tulip_positions(rng):
    positions = [(0.00, 0.00, 1.12, 0.00, 0.00, 0.44)]
    for k in range(6):
        ang = k * (2 * np.pi / 6)
        r = 0.36
        x, y = r * np.cos(ang), r * np.sin(ang)
        positions.append((x, y, 1.00, -0.22 * y, 0.22 * x, 0.41))
    for k in range(9):
        ang = k * (2 * np.pi / 9) + 0.25
        r = 0.64
        x, y = r * np.cos(ang), r * np.sin(ang)
        z = 0.86 + rng.uniform(-0.04, 0.04)
        positions.append((x, y, z, -0.42 * y, 0.42 * x, 0.39))
    for k in range(9):
        ang = k * (2 * np.pi / 9) + 0.6
        r = 0.88
        x, y = r * np.cos(ang), r * np.sin(ang)
        z = 0.74 + rng.uniform(-0.04, 0.04)
        positions.append((x, y, z, -0.58 * y, 0.58 * x, 0.37))
    return positions


def load_pil_font(size):
    size = int(size)
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass

    for prop in [
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        font_manager.FontProperties(family="sans-serif", weight="bold"),
    ]:
        try:
            found = font_manager.findfont(prop, fallback_to_default=False)
            if found and os.path.exists(found):
                return ImageFont.truetype(found, size=size)
        except Exception:
            pass

    return ImageFont.load_default()


def load_emoji_font(size):
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/System/Library/Fonts/Apple Color Emoji.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=int(size))
            except OSError:
                pass
    return None


@st.cache_data(show_spinner="Rendering glowing 3D bouquet...")
def render_bouquet_gif(marker_size, frames, fps, petal_hex, bg_hex, bg_word, txt_hex, txt_size):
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

    points, colors, layers = [], [], []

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

    u = np.linspace(0, 2 * np.pi, 64)
    v = np.linspace(0.0, 1.0, 38)
    U, V = np.meshgrid(u, v)
    r_wrap = 0.21 + 0.96 * (V ** 1.12) + 0.04 * np.sin(6 * U) * (V ** 1.4)
    z_wrap = -1.78 + 2.10 * V + 0.07 * np.cos(3 * U) * V
    wx, wy = r_wrap * np.cos(U), r_wrap * np.sin(U)
    c_wrap = mix(wrap_dark, wrap_light, (0.5 + 0.5 * np.sin(U - 0.7)) * 0.75 + 0.25 * V)
    w_nrm = np.stack([np.cos(U), np.sin(U), np.full_like(U, -0.35)], axis=-1)
    add_points(np.stack([wx, wy, z_wrap], axis=-1), c_wrap, 0.0, w_nrm)

    u_r = np.linspace(0, 2 * np.pi, 56)
    v_r = np.linspace(-0.07, 0.07, 7)
    UR, VR = np.meshgrid(u_r, v_r)
    r_rib = 0.47 + 0.015 * np.cos(4 * UR)
    c_rib = mix(ribbon_dark, ribbon_light, 0.5 + 0.5 * np.cos(UR + 0.4))
    add_points(np.stack([r_rib * np.cos(UR), r_rib * np.sin(UR), -1.08 + VR], axis=-1), c_rib, 1.0)

    for side in [-1, 1]:
        t = np.linspace(0, np.pi, 22)
        s = np.linspace(-0.035, 0.035, 5)
        T, S = np.meshgrid(t, s)
        bx = side * (0.26 * np.sin(T))
        by = 0.49 + 0.10 * np.sin(T)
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

    tulip_positions = make_tulip_positions(rng)
    for idx, (x, y, z, tx, ty, sc) in enumerate(tulip_positions):
        build_tulip(np.array([x, y, z]), tx, ty, scale=sc, layer_id=2.0 + idx * 0.12)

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
    fig.patch.set_facecolor(bg_hex)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg_hex)

    intro_frames = max(6, int(frames * 0.22))

    def update(frame):
        ax.cla()
        ax.set_facecolor(bg_hex)
        ax.set_axis_off()
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.55, 1.55)
        ax.set_zlim(-1.95, 2.25)

        if frame < intro_frames:
            t_flare = (frame + 1) / intro_frames
            flare_alpha = 0.28 * np.sin(np.pi * t_flare)
            flare_size = marker_size * (4.0 + 9.0 * t_flare)
            ax.scatter(
                halo_pts[:, 0], halo_pts[:, 1], halo_pts[:, 2],
                c=[halo_cols], marker="o", s=flare_size,
                alpha=flare_alpha, linewidths=0, edgecolors="none",
            )
            n = max(1, int(total_pts * 0.06 * t_flare))
        else:
            progress = (frame - intro_frames + 1) / max(1, frames - intro_frames)
            n = max(1, int(total_pts * min(1.0, progress * 1.08)))
            glow_alpha = 0.14 * (1.0 - 0.5 * progress)
            ax.scatter(
                halo_pts[:, 0], halo_pts[:, 1], halo_pts[:, 2],
                c=[halo_cols], marker="o", s=marker_size * 5.5,
                alpha=glow_alpha, linewidths=0, edgecolors="none",
            )

        ax.scatter(
            pts[:n, 0], pts[:n, 1], pts[:n, 2],
            c=cols[:n], marker="s", s=marker_size,
            depthshade=True, linewidths=0, edgecolors="none",
        )
        ax.view_init(elev=22, azim=-75 + frame * 1.3)
        return ()

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)

    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        ani.save(tmp_path, writer=PillowWriter(fps=fps), dpi=115)
        plt.close(fig)

        clean_word = (bg_word or "").strip()
        if clean_word:
            im = Image.open(tmp_path)
            frames_out = []
            durations = im.info.get("duration", int(1000 / fps))
            max_w = int(im.width * 0.94)

            probe_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))
            current_size = 28
            font = load_pil_font(current_size)
            bbox = probe_draw.textbbox((0, 0), clean_word, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            while tw > max_w and current_size > 14:
                current_size -= 1
                font = load_pil_font(current_size)
                bbox = probe_draw.textbbox((0, 0), clean_word, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

            emoji_font = load_emoji_font(max(24, min(109, current_size)))
            txt_rgb = tuple(int(v * 255) for v in hex_to_rgb(txt_hex))
            shadow_rgb = (18, 8, 13, 215)

            try:
                for i in range(im.n_frames):
                    im.seek(i)
                    frame_rgba = im.convert("RGBA")
                    overlay = Image.new("RGBA", frame_rgba.size, (0, 0, 0, 0))
                    draw = ImageDraw.Draw(overlay)
                    x = max(8, (frame_rgba.width - tw) // 2)
                    y = max(8, frame_rgba.height - th - 24)

                    alpha_val = int(255 * min(0.98, 0.45 + 0.53 * ((i + 1) / max(1, im.n_frames))))
                    for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)]:
                        draw.text((x + dx, y + dy), clean_word, fill=shadow_rgb, font=font)
                    draw.text((x, y), clean_word, fill=(*txt_rgb, alpha_val), font=font)

                    if emoji_font is not None and "😍" in clean_word:
                        try:
                            draw.text(
                                (min(frame_rgba.width - 40, x + tw + 4), y),
                                "😍",
                                font=emoji_font,
                                embedded_color=True,
                            )
                        except TypeError:
                            pass

                    composed = Image.alpha_composite(frame_rgba, overlay)
                    frames_out.append(composed.convert("P", palette=Image.ADAPTIVE))

                frames_out[0].save(
                    tmp_path,
                    save_all=True,
                    append_images=frames_out[1:],
                    duration=durations,
                    loop=0,
                )
            finally:
                im.close()

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


gif_bytes = render_bouquet_gif(
    marker_size, frames, fps, petal_color, bg_color, bg_text, text_color, text_size
)
st.image(gif_bytes, width="stretch")
st.caption(f"Tulips: 25 | Word: {bg_text or 'None'}")
st.download_button("Download GIF", data=gif_bytes, file_name="diamond_bouquet.gif", mime="image/gif")
