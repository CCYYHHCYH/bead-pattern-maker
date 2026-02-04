import io
import json
from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageEnhance
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
import streamlit as st

try:
    from skimage import color as skcolor
except Exception:
    skcolor = None

DEFAULT_COLOR_DB = {
    "M01": {"name": "White", "rgb": [255, 255, 255]},
    "M02": {"name": "Black", "rgb": [0, 0, 0]},
    "M03": {"name": "Red", "rgb": [220, 20, 60]},
    "M04": {"name": "Dark Red", "rgb": [139, 0, 0]},
    "M05": {"name": "Orange", "rgb": [255, 140, 0]},
    "M06": {"name": "Yellow", "rgb": [255, 215, 0]},
    "M07": {"name": "Light Yellow", "rgb": [255, 250, 205]},
    "M08": {"name": "Green", "rgb": [34, 139, 34]},
    "M09": {"name": "Light Green", "rgb": [144, 238, 144]},
    "M10": {"name": "Dark Green", "rgb": [0, 100, 0]},
    "M11": {"name": "Blue", "rgb": [30, 144, 255]},
    "M12": {"name": "Light Blue", "rgb": [173, 216, 230]},
    "M13": {"name": "Dark Blue", "rgb": [0, 0, 139]},
    "M14": {"name": "Purple", "rgb": [128, 0, 128]},
    "M15": {"name": "Pink", "rgb": [255, 105, 180]},
    "M16": {"name": "Brown", "rgb": [139, 69, 19]},
    "M17": {"name": "Tan", "rgb": [210, 180, 140]},
    "M18": {"name": "Beige", "rgb": [245, 245, 220]},
    "M19": {"name": "Gray", "rgb": [128, 128, 128]},
    "M20": {"name": "Light Gray", "rgb": [211, 211, 211]},
    "M21": {"name": "Dark Gray", "rgb": [64, 64, 64]},
    "M22": {"name": "Skin Light", "rgb": [255, 224, 189]},
    "M23": {"name": "Skin Medium", "rgb": [210, 161, 130]},
    "M24": {"name": "Skin Dark", "rgb": [141, 85, 36]},
    "M25": {"name": "Teal", "rgb": [0, 128, 128]},
    "M26": {"name": "Olive", "rgb": [128, 128, 0]},
}


def normalize_color_db(data):
    if isinstance(data, dict):
        cleaned = {}
        for code, entry in data.items():
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("Color Name") or entry.get("color_name")
            rgb = entry.get("rgb") or entry.get("RGB") or entry.get("rgb_values")
            if name is None or rgb is None or len(rgb) != 3:
                continue
            cleaned[str(code)] = {"name": str(name), "rgb": [int(x) for x in rgb]}
        return cleaned if cleaned else None
    if isinstance(data, list):
        cleaned = {}
        for entry in data:
            if not isinstance(entry, dict):
                continue
            code = entry.get("code") or entry.get("Color Code") or entry.get("color_code")
            name = entry.get("name") or entry.get("Color Name") or entry.get("color_name")
            rgb = entry.get("rgb") or entry.get("RGB") or entry.get("rgb_values")
            if code is None or name is None or rgb is None or len(rgb) != 3:
                continue
            cleaned[str(code)] = {"name": str(name), "rgb": [int(x) for x in rgb]}
        return cleaned if cleaned else None
    return None


def load_color_db(json_path="mard_colors.json"):
    path = Path(json_path)
    if json_path and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            normalized = normalize_color_db(data)
            if normalized:
                return normalized, f"Loaded {len(normalized)} colors from {path.name}"
        except Exception:
            pass
    return DEFAULT_COLOR_DB, f"Using default {len(DEFAULT_COLOR_DB)} sample colors"


def normalize_image(img):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        base = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(base, img.convert("RGBA"))
        return img.convert("RGB")
    return img.convert("RGB")


def resize_image(img, target_width):
    width, height = img.size
    if width == 0 or height == 0:
        return img
    target_height = max(1, int(round(height * target_width / width)))
    return img.resize((target_width, target_height), Image.NEAREST)


def build_palette(color_db):
    codes = list(color_db.keys())
    rgb = np.array([color_db[c]["rgb"] for c in codes], dtype=np.float32)
    return codes, rgb


def rgb_to_lab(rgb):
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if arr.ndim == 1:
        arr = arr[None, None, :]
    elif arr.ndim == 2:
        arr = arr[None, :, :]
    return skcolor.rgb2lab(arr)


def quantize_image(img, palette_rgb, palette_codes):
    arr = np.asarray(img, dtype=np.float32)
    height, width, _ = arr.shape
    pixels = arr.reshape(-1, 3)
    if skcolor is None:
        diff = pixels[:, None, :] - palette_rgb[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        idx = np.argmin(dist2, axis=1)
    else:
        pixel_lab = rgb_to_lab(pixels).reshape(-1, 3)
        palette_lab = rgb_to_lab(palette_rgb).reshape(-1, 3)
        diff = pixel_lab[:, None, :] - palette_lab[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        idx = np.argmin(dist2, axis=1)
    quantized = palette_rgb[idx].astype(np.uint8).reshape(height, width, 3)
    code_map = np.array(palette_codes, dtype=object)[idx].reshape(height, width)
    return quantized, code_map


def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def pick_text_color(rgb):
    r, g, b = rgb
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


def hex_to_rgb(hex_color):
    value = hex_color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def swatch_style(value):
    if not isinstance(value, str) or not value.startswith("#"):
        return ""
    rgb = hex_to_rgb(value)
    text_rgb = pick_text_color(rgb)
    text_color = "black" if text_rgb == (0, 0, 0) else "white"
    return f"background-color: {value}; color: {text_color}; font-weight: 600;"


def color_db_key(color_db):
    return tuple(
        sorted(
            (code, color_db[code].get("name", code), tuple(color_db[code]["rgb"]))
            for code in color_db
        )
    )


def compute_legend_font_size(n_cols):
    if n_cols >= 14:
        return 6
    if n_cols >= 10:
        return 7
    if n_cols >= 7:
        return 8
    return 9


def draw_legend(ax, bom_rows, n_cols):
    if not bom_rows:
        ax.axis("off")
        return
    n_rows = math.ceil(len(bom_rows) / n_cols)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.axis("off")

    label_size = compute_legend_font_size(n_cols)
    for i, row in enumerate(bom_rows):
        r = i // n_cols
        c = i % n_cols
        hex_color = row["Swatch"]
        rgb = hex_to_rgb(hex_color)
        text_rgb = pick_text_color(rgb)
        text_color = "black" if text_rgb == (0, 0, 0) else "white"
        rect = patches.Rectangle(
            (c + 0.1, r + 0.2),
            0.8,
            0.6,
            facecolor=hex_color,
            edgecolor="#666666",
            linewidth=0.5,
        )
        ax.add_patch(rect)
        ax.text(
            c + 0.5,
            r + 0.5,
            f"{row['Code']} ({row['Count']})",
            ha="center",
            va="center",
            fontsize=label_size,
            color=text_color,
        )



def compute_tick_font_size(width, height):
    max_dim = max(width, height)
    if max_dim > 80:
        return 4
    if max_dim > 60:
        return 5
    if max_dim > 40:
        return 6
    if max_dim > 30:
        return 7
    return 8


def compute_label_font_size(cell_size, dpi, max_code_len, width, height):
    cell_points = cell_size * 72 / dpi
    size = cell_points * 0.55
    max_dim = max(width, height)
    if max_dim > 80:
        size *= 0.6
    elif max_dim > 60:
        size *= 0.7
    elif max_dim > 40:
        size *= 0.8
    elif max_dim > 30:
        size *= 0.9
    if max_code_len > 3:
        size *= 3 / max_code_len
    return max(4, min(size, 14))


def build_rgb_grid(code_map, color_db):
    height, width = code_map.shape
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            code = str(code_map[y, x])
            rgb[y, x] = color_db[code]["rgb"]
    return rgb


def render_blueprint_figure(
    code_map,
    color_db,
    cell_size=30,
    show_grid=True,
    show_labels=True,
    highlight_code=None,
    bom_rows=None,
    show_legend=True,
):
    height, width = code_map.shape
    rgb = build_rgb_grid(code_map, color_db)

    if highlight_code and highlight_code != "All Colors":
        gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
        gray_rgb = np.stack([gray, gray, gray], axis=-1)
        dim = (gray_rgb * 0.3 + 255 * 0.7).astype(np.uint8)
        mask = code_map == highlight_code
        rgb = np.where(mask[..., None], rgb, dim)

    if bom_rows is None:
        bom_rows = build_bom(code_map, color_db)

    dpi = 100
    base_w = min(16, max(6, width * cell_size / dpi))
    base_h = min(16, max(6, height * cell_size / dpi))
    legend_h = 0
    legend_cols = 1
    if show_legend and bom_rows:
        badge_w_in = 0.9
        legend_cols = max(1, min(len(bom_rows), int(base_w / badge_w_in)))
        legend_rows = math.ceil(len(bom_rows) / legend_cols)
        legend_h = max(1.0, legend_rows * 0.6)

    if legend_h > 0:
        fig = plt.figure(figsize=(base_w, base_h + legend_h), dpi=dpi)
        gs = fig.add_gridspec(2, 1, height_ratios=[base_h, legend_h], hspace=0.15)
        ax = fig.add_subplot(gs[0])
        ax_leg = fig.add_subplot(gs[1])
    else:
        fig, ax = plt.subplots(figsize=(base_w, base_h), dpi=dpi)
        ax_leg = None
    ax.imshow(rgb, interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)

    tick_size = compute_tick_font_size(width, height)
    ax.xaxis.set_ticks_position("top")
    ax.yaxis.set_ticks_position("left")
    ax.set_xticks(np.arange(width))
    ax.set_yticks(np.arange(height))
    ax.set_xticklabels([str(i + 1) for i in range(width)], fontsize=tick_size)
    ax.set_yticklabels([str(i + 1) for i in range(height)], fontsize=tick_size)
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.tick_params(axis="y", left=True, right=False, labelleft=True, labelright=False)
    ax.tick_params(axis="both", which="both", length=0, pad=2)
    if width > 40:
        plt.setp(ax.get_xticklabels(), rotation=90, va="bottom", ha="center")

    if show_grid:
        ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
        ax.grid(which="minor", color="#DDDDDD", linewidth=0.6)

    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_labels:
        label_size = 6
        target_code = (
            highlight_code if highlight_code and highlight_code != "All Colors" else None
        )
        if target_code:
            positions = np.argwhere(code_map == target_code)
            for y, x in positions:
                code = str(target_code)
                text_rgb = pick_text_color(color_db[code]["rgb"])
                text_color = "black" if text_rgb == (0, 0, 0) else "white"
                ax.text(
                    x,
                    y,
                    code,
                    ha="center",
                    va="center",
                    fontsize=label_size,
                    color=text_color,
                )
        else:
            for y in range(height):
                for x in range(width):
                    code = str(code_map[y, x])
                    text_rgb = pick_text_color(color_db[code]["rgb"])
                    text_color = "black" if text_rgb == (0, 0, 0) else "white"
                    ax.text(
                        x,
                        y,
                        code,
                        ha="center",
                        va="center",
                        fontsize=label_size,
                        color=text_color,
                    )

    if ax_leg is not None:
        draw_legend(ax_leg, bom_rows, legend_cols)
        fig.subplots_adjust(hspace=0.15)
    else:
        fig.tight_layout(pad=0.4)
    return fig


def scale_preview(img, max_size=600):
    width, height = img.size
    scale = max(1, int(max_size / max(width, height)))
    return img.resize((width * scale, height * scale), Image.NEAREST)


def build_bom(code_map, color_db):
    pairs = {}
    for code in code_map.ravel():
        pairs[code] = pairs.get(code, 0) + 1
    rows = []
    for code, count in sorted(pairs.items(), key=lambda item: item[1], reverse=True):
        entry = color_db[str(code)]
        rows.append(
            {
                "Swatch": rgb_to_hex(entry["rgb"]),
                "Code": str(code),
                "Name": entry["name"],
                "Count": int(count),
            }
        )
    return rows


def build_bom_csv(rows):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Color Code", "Color Name", "RGB Hex", "Count"])
    for row in rows:
        writer.writerow([row["Code"], row["Name"], row["Swatch"], row["Count"]])
    return output.getvalue().encode("utf-8")


@st.cache_data(show_spinner=False)
def process_image(image_bytes, width, saturation, brightness, color_db):
    image = normalize_image(Image.open(io.BytesIO(image_bytes)))
    image = ImageEnhance.Color(image).enhance(saturation)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    resized = resize_image(image, width)
    palette_codes, palette_rgb = build_palette(color_db)
    quantized_arr, code_map = quantize_image(resized, palette_rgb, palette_codes)
    quantized_img = Image.fromarray(quantized_arr, mode="RGB")
    return image, resized, quantized_img, code_map


def figure_to_png_bytes(fig, dpi=300):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    return buffer.getvalue()


def figure_to_pdf_bytes(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0.1)
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def render_blueprint_assets(
    code_map,
    color_key,
    cell_size,
    show_grid,
    show_labels,
):
    color_db = {code: {"name": name, "rgb": list(rgb)} for code, name, rgb in color_key}
    bom_rows = build_bom(code_map, color_db)
    fig = render_blueprint_figure(
        code_map,
        color_db,
        cell_size=cell_size,
        show_grid=show_grid,
        show_labels=show_labels,
        bom_rows=bom_rows,
    )
    png_bytes = figure_to_png_bytes(fig, dpi=300)
    pdf_bytes = figure_to_pdf_bytes(fig)
    plt.close(fig)
    return png_bytes, pdf_bytes


@st.cache_data(show_spinner=False)
def render_assist_png(
    code_map,
    color_key,
    cell_size,
    show_grid,
    show_labels,
    highlight_code,
):
    color_db = {code: {"name": name, "rgb": list(rgb)} for code, name, rgb in color_key}
    bom_rows = build_bom(code_map, color_db)
    fig = render_blueprint_figure(
        code_map,
        color_db,
        cell_size=cell_size,
        show_grid=show_grid,
        show_labels=show_labels,
        highlight_code=highlight_code,
        bom_rows=bom_rows,
        show_legend=False,
    )
    png_bytes = figure_to_png_bytes(fig, dpi=150)
    plt.close(fig)
    return png_bytes


def main():
    st.set_page_config(page_title="Fuse Bead Pattern Generator", layout="wide")
    st.title("Fuse Bead Pattern Generator (拼豆图纸生成工具)")
    st.caption("Upload an image to generate a fuse bead blueprint and bill of materials.")

    color_db, color_db_info = load_color_db()

    uploaded = st.file_uploader(
        "Upload your image (Drag & Drop or Click)", type=["png", "jpg", "jpeg"]
    )

    if uploaded is None:
        st.info(
            "Drag and drop an image above to get started. "
            "You can also click to select a file."
        )
        st.stop()

    st.sidebar.header("Controls")
    width = st.sidebar.slider("Width (in beads)", 10, 102, 52)
    cell_size = st.sidebar.slider("Cell Size (px)", 20, 50, 30)
    saturation = st.sidebar.slider("Saturation", 0.5, 1.5, 1.0, 0.05)
    brightness = st.sidebar.slider("Brightness", 0.5, 1.5, 1.0, 0.05)
    assist_mode = st.sidebar.checkbox("Bead Assist Mode", value=False)
    show_grid = st.sidebar.checkbox("Show Grid", value=True)
    show_labels = st.sidebar.checkbox("Show Labels", value=True)
    st.sidebar.caption(color_db_info)

    with st.spinner("Processing image..."):
        image_bytes = uploaded.getvalue()
        image, resized, quantized_img, code_map = process_image(
            image_bytes, width, saturation, brightness, color_db
        )
        bom_rows = build_bom(code_map, color_db)
        bom_csv = build_bom_csv(bom_rows)

    color_key = color_db_key(color_db)
    with st.spinner("Rendering..."):
        png_bytes, pdf_bytes = render_blueprint_assets(
            code_map,
            color_key,
            cell_size,
            show_grid,
            show_labels,
        )

    st.subheader("Preview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original**")
        st.image(image, use_container_width=True)
    with col2:
        st.markdown("**Pixelated Preview**")
        st.image(scale_preview(quantized_img), use_container_width=False)
        st.caption(f"{resized.width} x {resized.height} beads")

    st.subheader("Blueprint")
    if assist_mode:
        used_codes = [row["Code"] for row in bom_rows]
        options = ["All Colors"] + used_codes
        highlight_code = st.sidebar.selectbox("Select Color to Highlight", options)
        if highlight_code == "All Colors":
            st.image(png_bytes, use_container_width=True)
        else:
            with st.spinner("Rendering..."):
                assist_png = render_assist_png(
                    code_map,
                    color_key,
                    cell_size,
                    show_grid,
                    show_labels,
                    highlight_code,
                )
            st.image(assist_png, use_container_width=True)
    else:
        st.image(png_bytes, use_container_width=True)
    st.download_button(
        "Download Blueprint PNG",
        data=png_bytes,
        file_name="blueprint.png",
        mime="image/png",
    )
    st.download_button(
        "Download Blueprint PDF (A4)",
        data=pdf_bytes,
        file_name="blueprint.pdf",
        mime="application/pdf",
    )

    st.subheader("Bill of Materials")
    if bom_rows:
        df = pd.DataFrame(bom_rows)
        try:
            styled = df.style.map(swatch_style, subset=["Swatch"])
            st.dataframe(
                styled,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Swatch": st.column_config.TextColumn("Swatch", width="small"),
                    "Code": st.column_config.TextColumn("Code", width="small"),
                    "Name": st.column_config.TextColumn("Name", width="medium"),
                    "Count": st.column_config.NumberColumn("Count", width="small"),
                },
            )
        except Exception:
            st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download BOM as CSV",
            data=bom_csv,
            file_name="bom.csv",
            mime="text/csv",
        )
    else:
        st.info("No beads detected. Try a different image or width.")


if __name__ == "__main__":
    main()
