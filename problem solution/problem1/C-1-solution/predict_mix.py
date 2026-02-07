# -*- coding: utf-8 -*-


from typing import List, Tuple, Iterable
import os
import math
import glob
import time

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# 你的 UNet
from unet import Unet


# -------------------- 基础工具 --------------------
def _is_gray(arr: np.ndarray) -> bool:
    """判断是否为灰度图（单通道）。"""
    return arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)


def _bgr_to_pil_rgb(tile_bgr: np.ndarray) -> Image.Image:
    """cv2(BGR/灰度) → PIL(RGB/灰度)。"""
    if _is_gray(tile_bgr):
        return Image.fromarray(tile_bgr if tile_bgr.ndim == 2 else tile_bgr[:, :, 0])
    rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _pil_to_ndarray(pil_img: Image.Image) -> np.ndarray:
    """PIL → ndarray（保持通道数：L→(H,W)，RGB→(H,W,3)，P→(H,W) + 调色板映射到RGB）"""
    # 若是 P 模式（调色板），试图先转成 'L' 看是否是标签图（通常 palette 的 index 就是类别id）
    if pil_img.mode == "P":
        # 直接转为 'L' 得到索引图（常见标签图），不做颜色映射
        return np.array(pil_img.convert("L"))
    return np.array(pil_img)


# -------------------- 切分 / 拼接 --------------------
def split_vertical_keep_width(
    img_bgr: np.ndarray,
    tile_h: int = 244,
    tile_w: int = 224,
    pad_color=(128, 128, 128),
) -> Tuple[List[np.ndarray], List[int]]:
    """
    竖向切分：宽固定为 tile_w，按 tile_h 为步长沿高度切分；末块不足在**底部**补灰。
    返回每块图与其“有效高度”（用于回拼时裁掉补边）。
    """
    H, W = img_bgr.shape[:2]
    if W != tile_w:
        raise ValueError(f"输入宽度 {W} 与期望 tile_w={tile_w} 不一致，请先处理为相同宽度。")

    n_tiles = math.ceil(H / tile_h)
    tiles, valid_heights = [], []

    for i in range(n_tiles):
        y0 = i * tile_h
        y1 = min(y0 + tile_h, H)
        crop = img_bgr[y0:y1, :]
        valid_h = crop.shape[0]

        if valid_h < tile_h:
            pad_bottom = tile_h - valid_h
            if _is_gray(crop):
                crop = cv2.copyMakeBorder(crop, 0, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=int(pad_color[0]))
            else:
                crop = cv2.copyMakeBorder(crop, 0, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=pad_color)

        tiles.append(crop)
        valid_heights.append(valid_h)

    return tiles, valid_heights


def stitch_vertical(
    tiles: List[np.ndarray],
    valid_heights: List[int],
    final_h: int,
    tile_w: int,
) -> np.ndarray:
    """竖向拼接，末块裁掉底部补灰，恢复到 final_h×tile_w。"""
    rows = []
    for t, vh in zip(tiles, valid_heights):
        rows.append(t[:vh, :])
    out = np.vstack(rows)
    assert out.shape[0] == final_h and out.shape[1] == tile_w, "拼接尺寸不一致"
    return out


# -------------------- 二值化后处理（背景白255，目标黑0） --------------------
def to_binary_mask_bgw(pred_img: np.ndarray) -> np.ndarray:
    """
    将 UNet 的可视化/标签输出转成二值图：
        - 输出 uint8, 0=目标(黑), 255=背景(白)
    兼容几种常见情况：
        1) 单通道标签（0/1 或 0/255 或多类 id）→ >0 视为目标
        2) RGB 可视化（原图+彩色叠加）→ 用 HSV 的 S 通道 Otsu 阈值分离着色区域
    """
    # 情况1：单通道（或从 Palette 转 L 得到的索引图）
    if pred_img.ndim == 2:
        # 先标准化到 {0,1}
        mask01 = (pred_img > 0).astype(np.uint8)
        # 需要目标=0，背景=255 → 背景=1 → 255，目标=0 → 0
        bin_out = (1 - mask01) * 255
        return bin_out.astype(np.uint8)

    # 情况2：RGB 可视化 → HSV.S 用 Otsu
    # 注意：若你的 detect_image 返回的就是“纯色mask图像”，也能被下面逻辑正确二值化
    hsv = cv2.cvtColor(pred_img, cv2.COLOR_BGR2HSV) if pred_img.shape[2] == 3 else cv2.cvtColor(pred_img, cv2.COLOR_BGRA2BGR)
    S = hsv[:, :, 1]
    # Otsu 自动阈值，较鲁棒地区分“高饱和着色区域(目标)”与“低饱和背景/原图”
    _thr, s_bin = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # s_bin=255 表示“目标区域” → 我们要目标=0 → 取反
    bin_inv = cv2.bitwise_not(s_bin)

    # 小形态学清理（可按需调小/关闭）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel, iterations=1)
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, kernel, iterations=1)

    return bin_inv.astype(np.uint8)


# -------------------- 推理（单块/单图） --------------------
def infer_tile_binary(
    tile_bgr: np.ndarray,
    unet: Unet,
    count: bool,
    name_classes: List[str],
) -> np.ndarray:
    """
    单块推理：cv2(BGR) → PIL → unet.detect_image → ndarray → **二值化**(背景白255, 目标黑0)。
    返回：二值图 (H, W)，uint8。
    """
    pil_in = _bgr_to_pil_rgb(tile_bgr)
    pil_out = unet.detect_image(pil_in, count=count, name_classes=name_classes)
    out_arr = _pil_to_ndarray(pil_out)

    # 若 detect_image 返回的是 RGB，可先保证通道顺序是 BGR 再做 HSV（to_binary 会处理）
    if out_arr.ndim == 3 and out_arr.shape[2] == 3:
        # PIL 转来的 ndarray 是 RGB，to_binary 里用的是 BGR→HSV；这里先转 BGR
        out_arr = cv2.cvtColor(out_arr, cv2.COLOR_RGB2BGR)

    bin_tile = to_binary_mask_bgw(out_arr)

    # 强制回块尺寸（防止可视化环节有缩放）
    if bin_tile.shape[:2] != tile_bgr.shape[:2]:
        bin_tile = cv2.resize(bin_tile, (tile_bgr.shape[1], tile_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return bin_tile


def process_image_by_vertical_tiles_binary(
    in_path: str,
    out_path: str,
    unet: Unet,
    tile_h: int = 244,
    tile_w: int = 224,
    pad_color=(128, 128, 128),
    count: bool = False,
    name_classes: List[str] = None,
) -> None:
    """
    单图流程：cv2读入 → 竖切 → 逐块推理并二值化 → 竖向拼接 → cv2写出（单通道PNG）。
    """
    img = cv2.imread(in_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{in_path}")
    H, W = img.shape[:2]

    tiles, valid_heights = split_vertical_keep_width(img, tile_h=tile_h, tile_w=tile_w, pad_color=pad_color)

    bin_tiles: List[np.ndarray] = []
    for t in tiles:
        bin_t = infer_tile_binary(t, unet, count=count, name_classes=name_classes or ["background", "1"])
        bin_tiles.append(bin_t)

    stitched_bin = stitch_vertical(bin_tiles, valid_heights, final_h=H, tile_w=tile_w)

    # 保存为单通道 PNG。注意：0=黑(目标)，255=白(背景)
    os.makedirs(os.path.dirname(out_path), exist_ok=True) if os.path.dirname(out_path) else None
    cv2.imwrite(out_path, stitched_bin)


# -------------------- 批量处理文件夹 --------------------
def _gather_images(in_dir: str, patterns: Iterable[str], recursive: bool = True) -> List[str]:
    paths: List[str] = []
    if recursive:
        for p in patterns:
            paths.extend(glob.glob(os.path.join(in_dir, "**", p), recursive=True))
    else:
        for p in patterns:
            paths.extend(glob.glob(os.path.join(in_dir, p)))
    return sorted(set(paths))


def process_folder_by_vertical_tiles_binary(
    in_dir: str,
    out_dir: str,
    unet: Unet,
    tile_h: int = 244,
    tile_w: int = 224,
    pad_color=(128, 128, 128),
    count: bool = False,
    name_classes: List[str] = None,
    patterns: Tuple[str, ...] = ("*.png", "*.jpg", "*.jpeg", "*.bmp"),
    recursive: bool = True,
    mirror_structure: bool = True,
    suffix: str = "_unet_bin",
) -> None:
    """
    批量：为每张图生成**二值结果图**（背景白、目标黑），统一 .png 后缀。
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = _gather_images(in_dir, patterns, recursive=recursive)
    if not paths:
        print(f"[警告] 在 {in_dir} 下未找到图像：{patterns}")
        return

    t0 = time.time()
    ok = 0
    for src in tqdm(paths, desc="批量UNet二值推理", unit="img"):
        rel = os.path.relpath(os.path.dirname(src), in_dir) if mirror_structure else ""
        stem = os.path.splitext(os.path.basename(src))[0]
        out_subdir = os.path.join(out_dir, rel) if rel != "." else out_dir
        os.makedirs(out_subdir, exist_ok=True)
        out_path = os.path.join(out_subdir, f"{stem}{suffix}.png")

        try:
            process_image_by_vertical_tiles_binary(
                in_path=src,
                out_path=out_path,
                unet=unet,
                tile_h=tile_h,
                tile_w=tile_w,
                pad_color=pad_color,
                count=count,
                name_classes=name_classes or ["background", "1"],
            )
            ok += 1
        except Exception as e:
            print(f"[跳过] {src} 错误：{e}")

    print(f"[完成] {ok}/{len(paths)} 张完成，用时 {time.time()-t0:.2f}s。输出：{out_dir}")


if __name__ == "__main__":
    unet = Unet()

    in_dir = r"img-1"        # 输入文件夹
    out_dir = r"result1.1"  # 输出文件夹

    process_folder_by_vertical_tiles_binary(
        in_dir=in_dir,
        out_dir=out_dir,
        unet=unet,
        tile_h=244,
        tile_w=244,                  # 输入宽=224
        pad_color=(128, 128, 128),   # 末块底部补齐颜色
        count=False,
        name_classes=["background", "1"],
        patterns=("*.png", "*.jpg", "*.jpeg", "*.bmp"),
        recursive=True,
        mirror_structure=True,       # 若想全部平铺到 out_dir，设为 False
        suffix="_unet_bin",          # 输出文件名后缀
    )

    print("[完成] 二值结果已生成。")
