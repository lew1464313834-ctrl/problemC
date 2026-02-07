import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, interpolate, signal
from skimage import measure, morphology
import warnings
import os
import json
from tqdm import tqdm
from pathlib import Path
import time
import csv  # 添加csv模块

warnings.filterwarnings('ignore')  # 忽略拟合过程中的警告

# 添加常量定义
IMAGE_WIDTH_MM = 244  # 图像宽度(mm)
IMAGE_HEIGHT_MM = 1350  # 图像高度(mm)
DPI = 65.73  # DPI值


def sample_and_fit_sinusoidal_fractures(binary_img, min_points=30,
                                        show_results=True, max_fractures=10,
                                        sampling_interval=3, min_r_squared=0.6,
                                        interpolation_method='cubic'):
    """
    对二值化图像中的黑色像素进行采样、插值和正弦拟合

    参数:
    binary_img: 二值化图像，裂缝为黑色(0)，背景为白色(255)
    min_points: 最小点数要求，少于这个点数的裂缝不进行拟合
    show_results: 是否显示处理结果
    max_fractures: 最多处理的裂缝数量
    sampling_interval: 采样间隔（像素）
    min_r_squared: 最小R²值，低于此值的拟合被认为不成功
    interpolation_method: 插值方法，可选 'linear', 'cubic', 'spline', 'pchip'

    返回:
    result_img: 标注了正弦拟合结果的图像（三通道）
    fracture_data: 拟合数据列表，每个元素是一个字典，包含拟合参数和评估指标
    """
    # 创建结果图像（三通道，以便绘制红色线条）
    if len(binary_img.shape) == 2:
        result_img = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
    else:
        result_img = binary_img.copy()

    # 获取裂缝区域（黑色像素）
    fracture_mask = binary_img == 0

    # 标记连通区域
    labeled_img = measure.label(fracture_mask)
    regions = measure.regionprops(labeled_img)

    # 按面积排序，优先处理大裂缝
    regions.sort(key=lambda x: x.area, reverse=True)

    fracture_data = []

    # 处理每个裂缝区域
    for i, region in enumerate(regions[:max_fractures]):
        if region.area < min_points:
            continue  # 跳过太小的区域

        # 获取裂缝像素坐标
        y_coords, x_coords = region.coords[:, 0], region.coords[:, 1]

        # 按x坐标排序
        sort_idx = np.argsort(x_coords)
        x_coords, y_coords = x_coords[sort_idx], y_coords[sort_idx]

        # 确保x坐标是严格递增的（去除重复值）
        unique_x, indices = np.unique(x_coords, return_index=True)
        if len(unique_x) < 5:  # 如果去重后点数太少，跳过
            continue

        # 对于每个唯一的x，计算y的平均值
        unique_y = []
        for x_val in unique_x:
            y_vals = y_coords[x_coords == x_val]
            unique_y.append(np.mean(y_vals))

        x_coords, y_coords = unique_x, np.array(unique_y)

        # 采样：每隔sampling_interval个点取一个点
        if len(x_coords) > sampling_interval:
            indices = np.arange(0, len(x_coords), sampling_interval)
            x_sampled = x_coords[indices]
            y_sampled = y_coords[indices]
        else:
            x_sampled, y_sampled = x_coords, y_coords

        # 如果点数太少，跳过
        if len(x_sampled) < 5:
            continue

        # 使用不同的插值方法
        try:
            if interpolation_method == 'linear':
                # 线性插值
                x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                y_interp = np.interp(x_interp, x_sampled, y_sampled)

            elif interpolation_method == 'cubic':
                # 三次样条插值
                if len(x_sampled) > 3:
                    # 确保x_sampled是严格递增的
                    if not np.all(np.diff(x_sampled) > 0):
                        # 如果x_sampled不是严格递增，使用线性插值
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = np.interp(x_interp, x_sampled, y_sampled)
                    else:
                        tck = interpolate.splrep(x_sampled, y_sampled, s=0)
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = interpolate.splev(x_interp, tck, der=0)
                else:
                    continue

            elif interpolation_method == 'spline':
                # 平滑样条插值
                if len(x_sampled) > 3:
                    # 确保x_sampled是严格递增的
                    if not np.all(np.diff(x_sampled) > 0):
                        # 如果x_sampled不是严格递增，使用线性插值
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = np.interp(x_interp, x_sampled, y_sampled)
                    else:
                        spline = interpolate.UnivariateSpline(x_sampled, y_sampled, s=len(x_sampled) * 0.1)
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = spline(x_interp)
                else:
                    continue

            elif interpolation_method == 'pchip':
                # 分段三次Hermite插值
                if len(x_sampled) > 3:
                    # 确保x_sampled是严格递增的
                    if not np.all(np.diff(x_sampled) > 0):
                        # 如果x_sampled不是严格递增，使用线性插值
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = np.interp(x_interp, x_sampled, y_sampled)
                    else:
                        pchip = interpolate.PchipInterpolator(x_sampled, y_sampled)
                        x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                        y_interp = pchip(x_interp)
                else:
                    continue
            else:
                # 默认使用线性插值
                x_interp = np.linspace(np.min(x_sampled), np.max(x_sampled), 200)
                y_interp = np.interp(x_interp, x_sampled, y_sampled)
        except Exception as e:
            print(f"插值错误: {e}")
            continue

        # 对插值后的点进行正弦拟合
        fit_result = fit_sinusoidal_curve_robust(x_interp, y_interp, min_r_squared)

        if fit_result is not None:
            params, r_squared, x_fit, y_fit = fit_result

            # 存储拟合数据（包含更多信息）
            fracture_data.append({
                'region_id': i,
                'area': region.area,
                'params': params,  # [A, ω, φ, C]
                'r_squared': r_squared,
                'x_fit': x_fit,
                'y_fit': y_fit,
                'x_original': x_coords,
                'y_original': y_coords,
                'x_sampled': x_sampled,
                'y_sampled': y_sampled,
                'x_interp': x_interp,
                'y_interp': y_interp,
                'interpolation_method': interpolation_method
            })

            # 在结果图像上绘制拟合曲线（红色）
            for j in range(len(x_fit) - 1):
                cv2.line(result_img,
                         (int(x_fit[j]), int(y_fit[j])),
                         (int(x_fit[j + 1]), int(y_fit[j + 1])),
                         (0, 0, 255), 2)  # 红色，线宽2

    # 显示结果（可选）
    if show_results:
        plt.figure(figsize=(15, 10))

        plt.subplot(2, 2, 1)
        plt.imshow(binary_img, cmap='gray')
        plt.title('二值化图像（裂缝为黑色）')
        plt.axis('off')

        plt.subplot(2, 2, 2)
        plt.imshow(result_img)
        plt.title('正弦拟合结果（红线标注）')
        plt.axis('off')

        # 显示采样和插值过程（如果至少有一个拟合成功的裂缝）
        if fracture_data:
            plt.subplot(2, 2, 3)
            # 获取第一个拟合成功的裂缝数据
            data = fracture_data[0]

            # 绘制原始点、采样点和插值点
            plt.scatter(data['x_original'], data['y_original'], c='blue', s=5, alpha=0.5, label='原始点')
            plt.scatter(data['x_sampled'], data['y_sampled'], c='green', s=30, label='采样点')
            plt.plot(data['x_fit'], data['y_fit'], 'r-', linewidth=2, label='正弦拟合')

            plt.gca().invert_yaxis()  # 反转y轴，使图像方向正确
            plt.legend()
            plt.title(f'插值方法: {interpolation_method}')
            plt.xlabel('X坐标')
            plt.ylabel('Y坐标')

            # 新增子图：显示抽样点和正弦拟合曲线
            plt.subplot(2, 2, 4)
            # 绘制抽样点
            plt.scatter(data['x_sampled'], data['y_sampled'], c='green', s=30, label='采样点', zorder=2)
            # 绘制正弦拟合曲线
            plt.plot(data['x_fit'], data['y_fit'], 'r-', linewidth=2, label='正弦拟合', zorder=1)

            plt.gca().invert_yaxis()  # 反转y轴，使图像方向正确
            plt.legend()
            plt.title('抽样点与正弦拟合曲线')
            plt.xlabel('X坐标')
            plt.ylabel('Y坐标')
        else:
            # 如果没有拟合数据，在第4个子图位置显示拟合评估指标
            plt.subplot(2, 2, 4)
            plt.axis('off')
            text = "未检测到符合正弦特征的裂缝"
            plt.text(0.1, 0.9, text, fontsize=10, verticalalignment='top')
            plt.title('拟合参数')

        plt.tight_layout()
        plt.show()

    return result_img, fracture_data


def sinusoidal_func(x, A, omega, phi, C):
    """
    正弦函数定义: y = A * sin(ω*x + φ) + C
    """
    return A * np.sin(omega * x + phi) + C


def fit_sinusoidal_curve_robust(x, y, min_r_squared=0.6):
    """
    对给定的点集进行鲁棒的正弦曲线拟合

    参数:
    x, y: 点集的坐标
    min_r_squared: 最小R²值，低于此值的拟合被认为不成功

    返回:
    如果拟合成功，返回 (参数, R²值, 拟合x, 拟合y)
    否则返回 None
    """
    try:
        # 预处理：去除异常值
        y_mean = np.mean(y)
        y_std = np.std(y)
        valid_indices = np.abs(y - y_mean) < 2 * y_std
        x_clean = x[valid_indices]
        y_clean = y[valid_indices]

        if len(x_clean) < 5:
            return None

        # 估计初始参数
        y_mean = np.mean(y_clean)
        y_amp = (np.max(y_clean) - np.min(y_clean)) / 2

        # 使用自相关函数估计频率
        y_normalized = y_clean - y_mean
        y_normalized = y_normalized / np.max(np.abs(y_normalized)) if np.max(np.abs(y_normalized)) > 0 else y_normalized

        # 计算自相关
        corr = np.correlate(y_normalized, y_normalized, mode='full')
        corr = corr[len(corr) // 2:]

        # 找到第一个峰值（忽略零滞后）
        peaks, _ = signal.find_peaks(corr)
        if len(peaks) > 0:
            first_peak = peaks[0]
            omega_guess = 2 * np.pi / first_peak if first_peak > 0 else 0.1
        else:
            # 如果没有找到峰值，使用默认值
            omega_guess = 0.1

        # 设置多组初始参数猜测
        initial_guesses = [
            [y_amp, omega_guess, 0, y_mean],
            [y_amp, omega_guess * 0.5, 0, y_mean],
            [y_amp, omega_guess * 2, 0, y_mean],
            [y_amp * 0.5, omega_guess, 0, y_mean],
            [y_amp * 2, omega_guess, 0, y_mean]
        ]

        best_params = None
        best_r_squared = -np.inf

        # 尝试多组初始参数
        for guess in initial_guesses:
            try:
                params, _ = optimize.curve_fit(sinusoidal_func, x_clean, y_clean, p0=guess, maxfev=5000)

                # 计算拟合值
                y_pred = sinusoidal_func(x_clean, *params)

                # 计算R²值
                ss_res = np.sum((y_clean - y_pred) ** 2)
                ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

                # 更新最佳拟合
                if r_squared > best_r_squared:
                    best_r_squared = r_squared
                    best_params = params

            except (RuntimeError, TypeError, ValueError):
                continue

        # 如果所有初始参数都失败，返回None
        if best_params is None:
            return None

        # 如果R²值太低，认为拟合不成功
        if best_r_squared < min_r_squared:
            return None

        # 生成平滑的拟合曲线
        x_fit = np.linspace(np.min(x_clean), np.max(x_clean), 1000)
        y_fit = sinusoidal_func(x_fit, *best_params)

        return best_params, best_r_squared, x_fit, y_fit

    except (RuntimeError, TypeError, ValueError):
        # 拟合失败
        return None


def find_optimal_method_for_sinusoidal(binary_img, candidate_methods=None):
    """
    为二值化图像找到最优的正弦拟合方法

    参数:
    binary_img: 二值化图像
    candidate_methods: 候选方法列表

    返回:
    best_method: 最佳方法参数
    best_result: 最佳结果
    all_results: 所有方法的结果
    """
    if candidate_methods is None:
        candidate_methods = [
            {'interpolation_method': 'cubic', 'sampling_interval': 1, 'min_r_squared': 0.6},
            {'interpolation_method': 'cubic', 'sampling_interval': 2, 'min_r_squared': 0.5},
            {'interpolation_method': 'spline', 'sampling_interval': 1, 'min_r_squared': 0.6},
            {'interpolation_method': 'spline', 'sampling_interval': 2, 'min_r_squared': 0.5},
            {'interpolation_method': 'pchip', 'sampling_interval': 1, 'min_r_squared': 0.5},
            {'interpolation_method': 'pchip', 'sampling_interval': 2, 'min_r_squared': 0.4},
            {'interpolation_method': 'linear', 'sampling_interval': 1, 'min_r_squared': 0.7},
            {'interpolation_method': 'linear', 'sampling_interval': 2, 'min_r_squared': 0.6},
        ]

    best_score = 0
    best_method = None
    best_result = None
    all_results = []

    for method_config in candidate_methods:
        try:
            result_img, fracture_data = sample_and_fit_sinusoidal_fractures(
                binary_img, show_results=False, **method_config
            )

            # 计算总体拟合质量分数（所有裂缝R²值的加权平均）
            if fracture_data:
                total_area = sum(data['area'] for data in fracture_data)
                weighted_r_squared = sum(data['r_squared'] * data['area'] for data in fracture_data) / total_area
                num_fractures = len(fracture_data)

                # 综合评分：拟合质量 * 裂缝数量权重
                quality_score = weighted_r_squared * min(1.0, num_fractures / 3.0)
            else:
                quality_score = 0
                weighted_r_squared = 0
                num_fractures = 0

            result = {
                'method_config': method_config,
                'result_img': result_img,
                'fracture_data': fracture_data,
                'quality_score': quality_score,
                'weighted_r_squared': weighted_r_squared,
                'num_fractures': num_fractures
            }
            all_results.append(result)

            if quality_score > best_score:
                best_score = quality_score
                best_method = method_config
                best_result = result

        except Exception as e:
            print(f"方法 {method_config} 失败: {e}")
            continue

    return best_method, best_result, all_results


def create_detailed_visualization(filename_stem, binary_img, best_result, output_path):
    """
    创建详细的可视化图像
    """
    if not best_result or not best_result['fracture_data']:
        return

    fracture_data = best_result['fracture_data']
    result_img = best_result['result_img']

    # 创建详细分析图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'正弦拟合详细分析 - {filename_stem}', fontsize=16)

    # 1. 原始二值化图像
    axes[0, 0].imshow(binary_img, cmap='gray')
    axes[0, 0].set_title('二值化图像')
    axes[0, 0].axis('off')

    # 2. 拟合结果图像
    axes[0, 1].imshow(result_img)
    axes[0, 1].set_title('正弦拟合结果')
    axes[0, 1].axis('off')

    # 3. 第一个裂缝的散点图和拟合
    if fracture_data:
        data = fracture_data[0]
        axes[0, 2].scatter(data['x_original'], data['y_original'],
                           c='lightblue', s=2, alpha=0.6, label='原始点')
        axes[0, 2].scatter(data['x_sampled'], data['y_sampled'],
                           c='blue', s=20, label='采样点', zorder=3)
        axes[0, 2].plot(data['x_fit'], data['y_fit'],
                        'r-', linewidth=2, label='正弦拟合', zorder=4)
        axes[0, 2].invert_yaxis()
        axes[0, 2].legend(fontsize=8)
        axes[0, 2].set_title(f'裂缝1 - R²={data["r_squared"]:.3f}')
        axes[0, 2].set_xlabel('X坐标')
        axes[0, 2].set_ylabel('Y坐标')

    # 4. 所有裂缝的拟合对比
    if len(fracture_data) > 1:
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, data in enumerate(fracture_data[:5]):
            color = colors[i % len(colors)]
            axes[1, 0].plot(data['x_fit'], data['y_fit'],
                            color=color, linewidth=2,
                            label=f'裂缝{i + 1} (R²={data["r_squared"]:.3f})')
        axes[1, 0].invert_yaxis()
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].set_title('所有裂缝拟合对比')
        axes[1, 0].set_xlabel('X坐标')
        axes[1, 0].set_ylabel('Y坐标')
    else:
        axes[1, 0].text(0.5, 0.5, '只检测到一条裂缝', ha='center', va='center')
        axes[1, 0].set_title('拟合对比')
        axes[1, 0].axis('off')

    # 5. 采样点和拟合曲线
    if fracture_data:
        data = fracture_data[0]
        axes[1, 1].scatter(data['x_sampled'], data['y_sampled'],
                           c='green', s=40, label='采样点', zorder=3)
        axes[1, 1].plot(data['x_fit'], data['y_fit'],
                        'r-', linewidth=3, label='正弦拟合', zorder=2)
        axes[1, 1].invert_yaxis()
        axes[1, 1].legend()
        axes[1, 1].set_title('采样点与正弦拟合曲线')
        axes[1, 1].set_xlabel('X坐标')
        axes[1, 1].set_ylabel('Y坐标')
        axes[1, 1].grid(True, alpha=0.3)

    # 6. 拟合参数统计
    axes[1, 2].axis('off')
    if fracture_data:
        text = "拟合参数统计:\n\n"
        for i, data in enumerate(fracture_data):
            A, omega, phi, C = data['params']
            text += f"裂缝 {i + 1}:\n"
            text += f"  y = {A:.2f}sin({omega:.4f}x + {phi:.2f}) + {C:.2f}\n"
            text += f"  R² = {data['r_squared']:.4f}\n"
            text += f"  面积 = {data['area']} 像素\n"
            text += f"  插值方法 = {data['interpolation_method']}\n\n"
        text += f"总计检测到 {len(fracture_data)} 条正弦裂缝"
    else:
        text = "未检测到符合正弦特征的裂缝"

    axes[1, 2].text(0.1, 0.9, text, fontsize=10, verticalalignment='top')
    axes[1, 2].set_title('拟合参数')

    plt.tight_layout()
    visualization_file = output_path / f"{filename_stem}_detailed_analysis.png"
    plt.savefig(visualization_file, dpi=150, bbox_inches='tight')
    plt.close()


def convert_params_to_physical(params, img_height_pixels, img_width_pixels):
    """
    将拟合参数转换为物理参数

    参数:
    params: 拟合参数 [A, ω, φ, C]
    img_height_pixels: 图像高度(像素)
    img_width_pixels: 图像宽度(像素)

    返回:
    物理参数 [R, P, β, C_physical]
    """
    A, omega, phi, C = params

    # 计算像素到毫米的转换因子
    # 假设图像分辨率为244×1350像素，DPI为65.73
    # 计算每像素对应的毫米数
    mm_per_pixel_x = IMAGE_WIDTH_MM / img_width_pixels
    mm_per_pixel_y = IMAGE_HEIGHT_MM / img_height_pixels

    # 振幅R (mm)
    R = A * mm_per_pixel_y

    # 周期P (mm)
    # 正弦周期公式: P = 2π/ω
    # 由于ω是角频率(弧度/像素)，需要转换为毫米
    period_pixels = 2 * np.pi / omega  # 周期(像素)
    P = period_pixels * mm_per_pixel_x  # 周期(mm)

    # 相位β (rad)
    beta = phi

    # 中心线位置C (mm)
    C_physical = C * mm_per_pixel_y

    return R, P, beta, C_physical


def save_sinusoidal_csv(filename_stem, fracture_data, img_shape, output_path):
    """
    保存正弦拟合结果的CSV文件

    参数:
    filename_stem: 文件名前缀
    fracture_data: 裂缝数据列表
    img_shape: 图像形状 (高度, 宽度)
    output_path: 输出路径
    """
    if not fracture_data:
        return

    csv_file = output_path / f"{filename_stem}_sinusoidal_parameters.csv"

    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # 写入表头
        writer.writerow(['裂缝编号', 'R (mm)', 'P (mm)', 'β (rad)', 'C (mm)', 'R²'])

        # 写入每个裂缝的数据
        for i, data in enumerate(fracture_data):
            # 转换参数为物理单位
            R, P, beta, C_physical = convert_params_to_physical(
                data['params'], img_shape[0], img_shape[1]
            )

            # 写入行数据
            writer.writerow([
                i + 1,
                f"{R:.4f}",
                f"{P:.4f}",
                f"{beta:.4f}",
                f"{C_physical:.4f}",
                f"{data['r_squared']:.4f}"
            ])

    print(f"CSV文件已保存: {csv_file}")


def batch_process_sinusoidal_fitting(input_folder, output_folder,
                                     image_extensions=None,
                                     save_visualizations=True,
                                     save_statistics=True,
                                     save_csv=True):
    """
    批量处理正弦拟合

    参数:
    input_folder: 输入文件夹（包含二值化图像）
    output_folder: 输出文件夹
    image_extensions: 支持的图像格式
    save_visualizations: 是否保存可视化图像
    save_statistics: 是否保存统计信息
    save_csv: 是否保存CSV文件

    返回:
    processing_summary: 处理摘要
    """
    if image_extensions is None:
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']

    # 创建输出文件夹
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    # 创建子文件夹
    fitted_images_path = output_path / "fitted_images"
    visualizations_path = output_path / "visualizations"
    statistics_path = output_path / "statistics"
    csv_path = output_path / "csv_files"

    fitted_images_path.mkdir(exist_ok=True)
    if save_visualizations:
        visualizations_path.mkdir(exist_ok=True)
    if save_statistics:
        statistics_path.mkdir(exist_ok=True)
    if save_csv:
        csv_path.mkdir(exist_ok=True)

    # 获取所有图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(input_path.glob(f"*{ext}")))
        image_files.extend(list(input_path.glob(f"*{ext.upper()}")))

    if not image_files:
        print(f"在 {input_folder} 中未找到支持的图像文件")
        return None

    print(f"找到 {len(image_files)} 个图像文件")

    # 处理统计信息
    processing_summary = {
        'total_images': len(image_files),
        'successful': 0,
        'failed': 0,
        'with_fractures': 0,
        'without_fractures': 0,
        'total_fractures_detected': 0,
        'method_usage': {},
        'average_r_squared': 0,
        'processing_time': 0,
        'results': []
    }

    start_time = time.time()

    # 批量处理
    for img_file in tqdm(image_files, desc="处理正弦拟合"):
        try:
            # 读取二值化图像
            binary_img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if binary_img is None:
                print(f"无法读取图像: {img_file}")
                processing_summary['failed'] += 1
                continue

            # 找到最优方法
            best_method, best_result, all_results = find_optimal_method_for_sinusoidal(binary_img)

            if best_result is None or not best_result['fracture_data']:
                print(f"图像 {img_file.name} 未检测到正弦裂缝")
                processing_summary['without_fractures'] += 1
                processing_summary['successful'] += 1

                # 保存原图（无拟合结果）
                output_filename = img_file.stem + "_no_sinusoidal_fractures" + img_file.suffix
                output_filepath = fitted_images_path / output_filename
                cv2.imwrite(str(output_filepath), binary_img)

                continue

            # 保存拟合结果图像
            output_filename = img_file.stem + "_sinusoidal_fitted" + img_file.suffix
            output_filepath = fitted_images_path / output_filename
            cv2.imwrite(str(output_filepath), best_result['result_img'])

            # 更新统计信息
            fracture_data = best_result['fracture_data']
            num_fractures = len(fracture_data)
            avg_r_squared = sum(data['r_squared'] for data in fracture_data) / num_fractures

            processing_summary['with_fractures'] += 1
            processing_summary['total_fractures_detected'] += num_fractures
            processing_summary['average_r_squared'] += avg_r_squared

            # 统计方法使用情况
            method_key = f"{best_method['interpolation_method']}_{best_method['sampling_interval']}"
            processing_summary['method_usage'][method_key] = processing_summary['method_usage'].get(method_key, 0) + 1

            processing_summary['successful'] += 1

            # 保存详细可视化（可选）
            if save_visualizations:
                create_detailed_visualization(img_file.stem, binary_img, best_result, visualizations_path)

            # 保存统计信息（可选）
            if save_statistics:
                save_sinusoidal_statistics(img_file.stem, best_result, all_results, statistics_path)

            # 保存CSV文件（可选）
            if save_csv:
                save_sinusoidal_csv(img_file.stem, fracture_data, binary_img.shape, csv_path)

            # 记录结果
            result_record = {
                'filename': img_file.name,
                'best_method': best_method,
                'num_fractures': num_fractures,
                'average_r_squared': avg_r_squared,
                'quality_score': best_result['quality_score'],
                'fracture_details': []
            }

            for i, data in enumerate(fracture_data):
                # 转换为物理参数
                R, P, beta, C_physical = convert_params_to_physical(data['params'], binary_img.shape[0],
                                                                    binary_img.shape[1])

                result_record['fracture_details'].append({
                    'fracture_id': i + 1,
                    'area': data['area'],
                    'r_squared': data['r_squared'],
                    'amplitude_pixels': data['params'][0],
                    'frequency_pixels': data['params'][1],
                    'phase': data['params'][2],
                    'offset_pixels': data['params'][3],
                    'amplitude_mm': R,
                    'period_mm': P,
                    'phase_rad': beta,
                    'offset_mm': C_physical
                })

            processing_summary['results'].append(result_record)

        except Exception as e:
            print(f"处理图像 {img_file.name} 时出错: {e}")
            processing_summary['failed'] += 1
            continue

    # 完成统计计算
    processing_summary['processing_time'] = time.time() - start_time
    if processing_summary['with_fractures'] > 0:
        processing_summary['average_r_squared'] /= processing_summary['with_fractures']

    # 保存处理摘要
    summary_file = output_path / "sinusoidal_processing_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(processing_summary, f, indent=2, ensure_ascii=False, default=str)

    # 打印处理结果
    print("\n" + "=" * 70)
    print("批量正弦拟合处理完成!")
    print("=" * 70)
    print(f"总图像数: {processing_summary['total_images']}")
    print(f"成功处理: {processing_summary['successful']}")
    print(f"处理失败: {processing_summary['failed']}")
    print(f"检测到正弦裂缝的图像: {processing_summary['with_fractures']}")
    print(f"未检测到正弦裂缝的图像: {processing_summary['without_fractures']}")
    print(f"总检测到的正弦裂缝数: {processing_summary['total_fractures_detected']}")

    if processing_summary['with_fractures'] > 0:
        print(f"平均R²值: {processing_summary['average_r_squared']:.4f}")
        print(
            f"平均每张图片检测到: {processing_summary['total_fractures_detected'] / processing_summary['with_fractures']:.2f} 条裂缝")

    print(f"总处理时间: {processing_summary['processing_time']:.2f} 秒")
    print(f"平均每张用时: {processing_summary['processing_time'] / processing_summary['total_images']:.2f} 秒")

    if processing_summary['method_usage']:
        print("\n最优方法使用统计:")
        for method, count in processing_summary['method_usage'].items():
            percentage = (count / processing_summary['with_fractures']) * 100
            print(f"  {method}: {count} 次 ({percentage:.1f}%)")

    print(f"\n结果保存在: {output_folder}")
    print("  - fitted_images/: 拟合结果图像")
    if save_visualizations:
        print("  - visualizations/: 详细分析图")
    if save_statistics:
        print("  - statistics/: 详细统计信息")
    if save_csv:
        print("  - csv_files/: CSV参数文件")
    print("=" * 70)

    return processing_summary


def save_sinusoidal_statistics(filename_stem, best_result, all_results, output_path):
    """
    保存正弦拟合的详细统计信息
    """
    stats = {
        'filename': filename_stem,
        'best_method': best_result['method_config'],
        'quality_score': best_result['quality_score'],
        'num_fractures': best_result['num_fractures'],
        'weighted_r_squared': best_result['weighted_r_squared'],
        'fracture_details': [],
        'all_methods': []
    }

    # 详细的裂缝信息
    if best_result['fracture_data']:
        for i, data in enumerate(best_result['fracture_data']):
            fracture_info = {
                'fracture_id': i + 1,
                'area': data['area'],
                'r_squared': data['r_squared'],
                'parameters': {
                    'amplitude': data['params'][0],
                    'frequency': data['params'][1],
                    'phase': data['params'][2],
                    'offset': data['params'][3]
                },
                'function_expression': f"y = {data['params'][0]:.2f}sin({data['params'][1]:.4f}x + {data['params'][2]:.2f}) + {data['params'][3]:.2f}",
                'interpolation_method': data['interpolation_method'],
                'num_original_points': len(data['x_original']),
                'num_sampled_points': len(data['x_sampled'])
            }
            stats['fracture_details'].append(fracture_info)

    # 所有方法的结果
    for result in all_results:
        method_stats = {
            'method_config': result['method_config'],
            'quality_score': result['quality_score'],
            'num_fractures': result['num_fractures'],
            'weighted_r_squared': result['weighted_r_squared']
        }
        stats['all_methods'].append(method_stats)

    # 按质量分数排序
    stats['all_methods'].sort(key=lambda x: x['quality_score'], reverse=True)

    stats_file = output_path / f"{filename_stem}_sinusoidal_statistics.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)


# 使用示例
if __name__ == "__main__":
    # 单张图像处理示例
    print("=== 单张图像正弦拟合示例 ===")

    # 读取二值化图像
    binary_path = "binary_result_global_otsu.jpg"
    binary_img = cv2.imread(binary_path, cv2.IMREAD_GRAYSCALE)

    if binary_img is None:
        # 创建示例二值化图像
        print("未找到图像，创建示例二值化图像...")
        binary_img = np.ones((400, 600), dtype=np.uint8) * 255

        # 添加多条正弦裂缝
        x1 = np.linspace(50, 550, 200)
        A1, omega1, phi1, C1 = 25, 0.03, 0, 100
        y1 = A1 * np.sin(omega1 * x1 + phi1) + C1
        for i in range(len(x1) - 1):
            cv2.line(binary_img, (int(x1[i]), int(y1[i])), (int(x1[i + 1]), int(y1[i + 1])), 0, 4)

        x2 = np.linspace(80, 520, 180)
        A2, omega2, phi2, C2 = 30, 0.025, np.pi / 4, 200
        y2 = A2 * np.sin(omega2 * x2 + phi2) + C2
        for i in range(len(x2) - 1):
            cv2.line(binary_img, (int(x2[i]), int(y2[i])), (int(x2[i + 1]), int(y2[i + 1])), 0, 3)

    # 自动找最优方法
    best_method, best_result, all_results = find_optimal_method_for_sinusoidal(binary_img)

    if best_result and best_result['fracture_data']:
        print(f"最优方法: {best_method}")
        print(f"质量分数: {best_result['quality_score']:.4f}")
        print(f"检测到 {best_result['num_fractures']} 条正弦裂缝")

        # 显示最优结果
        result_img, fracture_data = sample_and_fit_sinusoidal_fractures(
            binary_img, show_results=True, **best_method
        )

        # 保存CSV文件
        save_sinusoidal_csv("single_example", fracture_data, binary_img.shape, Path("."))

        # 保存结果
        cv2.imwrite("single_sinusoidal_result.jpg", result_img)
        print("单张图像正弦拟合结果已保存为 'single_sinusoidal_result.jpg'")
    else:
        print("未检测到符合条件的正弦裂缝")

    # 批量处理示例
    print("\n=== 批量正弦拟合处理示例 ===")
    print("请设置输入和输出文件夹路径:")

    # 设置文件夹路径（请根据实际情况修改）
    input_folder = "binary_images"  # 二值化图像文件夹
    output_folder = "sinusoidal_fitting_results"  # 正弦拟合结果文件夹

    # 检查输入文件夹是否存在
    if os.path.exists(input_folder):
        print(f"开始批量处理文件夹: {input_folder}")

        # 执行批量处理
        summary = batch_process_sinusoidal_fitting(
            input_folder=input_folder,
            output_folder=output_folder,
            save_visualizations=True,  # 保存详细分析图
            save_statistics=True,  # 保存统计信息
            save_csv=True  # 保存CSV文件
        )

        if summary:
            print(f"批量处理完成！结果保存在: {output_folder}")

            # 显示关键统计信息
            if summary['with_fractures'] > 0:
                print(f"\n关键统计:")
                print(
                    f"正弦裂缝检出率: {summary['with_fractures']}/{summary['successful']} ({100 * summary['with_fractures'] / summary['successful']:.1f}%)")
                print(f"平均拟合质量(R²): {summary['average_r_squared']:.4f}")
                print(f"总检测裂缝数: {summary['total_fractures_detected']}")
        else:
            print("批量处理失败！")
    else:
        print(f"输入文件夹 '{input_folder}' 不存在")
        print("请创建输入文件夹并放入二值化图像文件，或修改代码中的文件夹路径")

        # 创建示例文件夹结构
        print("\n创建示例文件夹结构...")
        os.makedirs(input_folder, exist_ok=True)
        print(f"已创建文件夹: {input_folder}")
        print(f"请将二值化图像放入该文件夹（裂缝为黑色，背景为白色），然后重新运行程序")