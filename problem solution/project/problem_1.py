import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters
import os
import json
from tqdm import tqdm
from pathlib import Path
import time


def advanced_binarization(image, method_type='adaptive', method='gaussian',
                          sensitivity=0.5, manual_threshold=0.3,
                          block_size_factor=0.03, c_value_factor=30,
                          show_results=True, invert_on_save=True):
    """
    高级二值化处理，支持全局阈值和自适应阈值两大类方法
    """
    # 确保图像是灰度图
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 确保图像是float类型，范围[0,1]
    if image.dtype != np.float32 and image.dtype != np.float64:
        image = image.astype(np.float32) / 255.0

    threshold_info = {}

    # 全局阈值方法
    if method_type == 'global':
        if method == 'otsu':
            threshold = filters.threshold_otsu(image)
            binary_img = (image < threshold)
            threshold_info = {'method': 'Otsu', 'threshold': threshold}
        elif method == 'manual':
            threshold = manual_threshold
            binary_img = (image < threshold)
            threshold_info = {'method': 'Manual', 'threshold': threshold}
        elif method == 'triangle':
            threshold = filters.threshold_triangle(image)
            binary_img = (image < threshold)
            threshold_info = {'method': 'Triangle', 'threshold': threshold}
        elif method == 'li':
            threshold = filters.threshold_li(image)
            binary_img = (image < threshold)
            threshold_info = {'method': 'Li', 'threshold': threshold}
        elif method == 'yen':
            threshold = filters.threshold_yen(image)
            binary_img = (image < threshold)
            threshold_info = {'method': 'Yen', 'threshold': threshold}
        elif method == 'isodata':
            threshold = filters.threshold_isodata(image)
            binary_img = (image < threshold)
            threshold_info = {'method': 'IsoData', 'threshold': threshold}
        else:
            raise ValueError(f"不支持的全局阈值方法: {method}")

        # 转换为uint8，裂缝为0，背景为255
        binary_img = np.where(binary_img, 0, 255).astype(np.uint8)

    # 自适应阈值方法
    elif method_type == 'adaptive':
        # 将图像转换为8位无符号整数，范围[0,255]
        img_8bit = (image * 255).astype(np.uint8)

        # 计算块大小 - 基于图像大小
        block_size = max(11, int(min(image.shape) * block_size_factor))
        if block_size % 2 == 0:  # 确保块大小是奇数
            block_size += 1

        # 计算C值 - 基于敏感度
        c_value = int((1 - sensitivity) * c_value_factor)

        if method == 'gaussian':
            adaptive_method_cv = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            binary_img = cv2.adaptiveThreshold(
                img_8bit, 255, adaptive_method_cv,
                cv2.THRESH_BINARY, block_size, c_value
            )
            threshold_info = {
                'method': 'Adaptive Gaussian',
                'block_size': block_size,
                'c_value': c_value,
                'sensitivity': sensitivity
            }
        elif method == 'mean':
            adaptive_method_cv = cv2.ADAPTIVE_THRESH_MEAN_C
            binary_img = cv2.adaptiveThreshold(
                img_8bit, 255, adaptive_method_cv,
                cv2.THRESH_BINARY, block_size, c_value
            )
            threshold_info = {
                'method': 'Adaptive Mean',
                'block_size': block_size,
                'c_value': c_value,
                'sensitivity': sensitivity
            }
        else:
            raise ValueError(f"不支持的自适应阈值方法: {method}")

        # 反转颜色：背景为白色，裂缝为黑色
        binary_img = cv2.bitwise_not(binary_img)
    else:
        raise ValueError(f"不支持的方法类型: {method_type}")

    # 创建用于保存的图像（根据invert_on_save参数决定是否反转）
    if invert_on_save:
        binary_img_for_save = cv2.bitwise_not(binary_img)
    else:
        binary_img_for_save = binary_img.copy()

    # 计算质量指标
    fracture_pixels = np.sum(binary_img == 0)
    total_pixels = binary_img.size
    fracture_ratio = fracture_pixels / total_pixels

    # 显示结果（可选）
    if show_results:
        plt.figure(figsize=(20, 12))

        # 原始图像
        plt.subplot(2, 4, 1)
        plt.imshow(image, cmap='gray')
        plt.title('预处理后的图像')
        plt.axis('off')

        # 二值化结果
        plt.subplot(2, 4, 2)
        plt.imshow(binary_img, cmap='gray')
        plt.title('二值化图像（背景白色，裂缝黑色）')
        plt.axis('off')

        # 保存版本
        plt.subplot(2, 4, 3)
        plt.imshow(binary_img_for_save, cmap='gray')
        plt.title('保存时的图像')
        plt.axis('off')

        # 参数信息
        plt.subplot(2, 4, 4)
        plt.axis('off')
        info_text = f"方法类型: {method_type.upper()}\n"
        info_text += f"具体方法: {method.upper()}\n\n"

        if method_type == 'global':
            info_text += f"阈值: {threshold_info['threshold']:.4f}\n"
        else:  # adaptive
            info_text += f"块大小: {threshold_info['block_size']}\n"
            info_text += f"C值: {threshold_info['c_value']}\n"
            info_text += f"敏感度: {threshold_info['sensitivity']}\n"

        info_text += f"保存时反转: {invert_on_save}\n\n"
        info_text += f"裂缝像素数: {fracture_pixels}\n"
        info_text += f"总像素数: {total_pixels}\n"
        info_text += f"裂缝占比: {fracture_ratio:.4f}"

        plt.text(0.1, 0.9, info_text, fontsize=10, verticalalignment='top')
        plt.title('处理参数与统计')

        # 如果是全局阈值，显示阈值效果对比
        if method_type == 'global':
            global_methods = ['otsu', 'triangle', 'li', 'yen']
            for i, global_method in enumerate(global_methods):
                try:
                    plt.subplot(2, 4, 5 + i)
                    if global_method == 'otsu':
                        thresh = filters.threshold_otsu(image)
                    elif global_method == 'triangle':
                        thresh = filters.threshold_triangle(image)
                    elif global_method == 'li':
                        thresh = filters.threshold_li(image)
                    elif global_method == 'yen':
                        thresh = filters.threshold_yen(image)

                    temp_binary = (image < thresh)
                    temp_binary = np.where(temp_binary, 0, 255).astype(np.uint8)
                    fracture_ratio_temp = np.sum(temp_binary == 0) / temp_binary.size

                    plt.imshow(temp_binary, cmap='gray')
                    plt.title(f'{global_method.upper()}\n阈值: {thresh:.3f}\n裂缝比例: {fracture_ratio_temp:.3f}')
                    plt.axis('off')

                    if global_method == method:
                        for spine in plt.gca().spines.values():
                            spine.set_visible(True)
                            spine.set_color('red')
                            spine.set_linewidth(3)
                except:
                    plt.subplot(2, 4, 5 + i)
                    plt.axis('off')
                    plt.text(0.5, 0.5, f'{global_method.upper()}\n无法计算',
                             ha='center', va='center')
        else:  # adaptive
            sensitivities = [0.3, 0.5, 0.7, 0.9]
            for i, sens in enumerate(sensitivities):
                plt.subplot(2, 4, 5 + i)
                img_8bit = (image * 255).astype(np.uint8)
                block_size = max(11, int(min(image.shape) * block_size_factor))
                if block_size % 2 == 0:
                    block_size += 1
                c_val = int((1 - sens) * c_value_factor)

                if method == 'gaussian':
                    temp_binary = cv2.adaptiveThreshold(
                        img_8bit, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY, block_size, c_val
                    )
                else:
                    temp_binary = cv2.adaptiveThreshold(
                        img_8bit, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                        cv2.THRESH_BINARY, block_size, c_val
                    )

                temp_binary = cv2.bitwise_not(temp_binary)
                plt.imshow(temp_binary, cmap='gray')
                plt.title(f'敏感度: {sens}\nC值: {c_val}')
                plt.axis('off')

        plt.tight_layout()
        plt.show()

        # 打印详细信息
        print("=" * 50)
        print("二值化处理完成")
        print("=" * 50)
        print(f"方法类型: {method_type.upper()}")
        print(f"具体方法: {method.upper()}")

        if method_type == 'global':
            print(f"阈值: {threshold_info['threshold']:.6f}")
        else:
            print(f"块大小: {threshold_info['block_size']}")
            print(f"C值: {threshold_info['c_value']}")
            print(f"敏感度: {threshold_info['sensitivity']}")

        print(f"保存时反转颜色: {invert_on_save}")
        print(f"裂缝像素比例: {fracture_ratio:.4f} ({fracture_pixels}/{total_pixels})")
        print("=" * 50)

    return binary_img, binary_img_for_save, threshold_info


def evaluate_binarization_quality(binary_img, original_img):
    """
    评估二值化质量

    参数:
    binary_img: 二值化图像
    original_img: 原始图像

    返回:
    quality_score: 质量分数 (0-1)
    metrics: 质量指标字典
    """
    # 计算基本统计
    fracture_pixels = np.sum(binary_img == 0)
    total_pixels = binary_img.size
    fracture_ratio = fracture_pixels / total_pixels

    # 计算边缘保持性（边缘检测对比）
    if len(original_img.shape) == 3:
        original_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = original_img.copy()

    # 原始图像边缘
    original_edges = cv2.Canny((original_gray * 255).astype(np.uint8), 50, 150)

    # 二值化图像边缘
    binary_edges = cv2.Canny(binary_img, 50, 150)

    # 计算边缘相似性
    edge_intersection = np.sum((original_edges > 0) & (binary_edges > 0))
    edge_union = np.sum((original_edges > 0) | (binary_edges > 0))
    edge_similarity = edge_intersection / edge_union if edge_union > 0 else 0

    # 计算连通性（连通区域数量）
    num_labels, labels = cv2.connectedComponents(255 - binary_img)  # 反转以分析裂缝区域
    connectivity_score = 1.0 / max(1, num_labels - 1)  # 减去背景标签

    # 计算噪声水平（小连通区域比例）
    region_sizes = [np.sum(labels == i) for i in range(1, num_labels)]
    if region_sizes:
        small_regions = sum(1 for size in region_sizes if size < 50)
        noise_ratio = small_regions / len(region_sizes)
    else:
        noise_ratio = 1.0

    noise_score = 1.0 - noise_ratio

    # 综合质量分数
    quality_score = (
            0.3 * edge_similarity +  # 边缘保持性权重30%
            0.3 * connectivity_score +  # 连通性权重30%
            0.2 * noise_score +  # 噪声控制权重20%
            0.2 * min(1.0, fracture_ratio * 10)  # 合理的裂缝比例权重20%
    )

    metrics = {
        'fracture_ratio': fracture_ratio,
        'edge_similarity': edge_similarity,
        'connectivity_score': connectivity_score,
        'noise_score': noise_score,
        'num_regions': num_labels - 1,
        'quality_score': quality_score
    }

    return quality_score, metrics


def find_optimal_method(image, candidate_methods=None):
    """
    为图像找到最优的二值化方法

    参数:
    image: 输入图像
    candidate_methods: 候选方法列表，如果为None则使用默认方法

    返回:
    best_method: 最佳方法信息
    best_result: 最佳二值化结果
    all_results: 所有方法的结果
    """
    if candidate_methods is None:
        candidate_methods = [
            {'method_type': 'adaptive', 'method': 'gaussian', 'sensitivity': 0.4},
            {'method_type': 'adaptive', 'method': 'gaussian', 'sensitivity': 0.5},
            {'method_type': 'adaptive', 'method': 'gaussian', 'sensitivity': 0.6},
            {'method_type': 'adaptive', 'method': 'mean', 'sensitivity': 0.5},
            {'method_type': 'global', 'method': 'otsu'},
            {'method_type': 'global', 'method': 'triangle'},
            {'method_type': 'global', 'method': 'li'},
            {'method_type': 'global', 'method': 'yen'},
        ]

    best_score = -1
    best_method = None
    best_result = None
    all_results = []

    for method_config in candidate_methods:
        try:
            # 尝试二值化
            binary_img, binary_save, threshold_info = advanced_binarization(
                image, show_results=False, **method_config
            )

            # 评估质量
            quality_score, metrics = evaluate_binarization_quality(binary_img, image)

            result = {
                'method_config': method_config,
                'binary_img': binary_img,
                'binary_save': binary_save,
                'threshold_info': threshold_info,
                'quality_score': quality_score,
                'metrics': metrics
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


def batch_process_images(input_folder, output_folder,
                         image_extensions=None,
                         save_comparison=True,
                         save_statistics=True):
    """
    批量处理图像文件夹

    参数:
    input_folder: 输入图像文件夹路径
    output_folder: 输出结果文件夹路径
    image_extensions: 支持的图像格式列表
    save_comparison: 是否保存对比图
    save_statistics: 是否保存统计信息

    返回:
    processing_summary: 处理摘要信息
    """
    if image_extensions is None:
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']

    # 创建输出文件夹
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    # 创建子文件夹
    best_results_path = output_path / "best_results"
    comparison_path = output_path / "comparisons"
    statistics_path = output_path / "statistics"

    best_results_path.mkdir(exist_ok=True)
    if save_comparison:
        comparison_path.mkdir(exist_ok=True)
    if save_statistics:
        statistics_path.mkdir(exist_ok=True)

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
        'method_usage': {},
        'average_quality': 0,
        'processing_time': 0,
        'results': []
    }

    start_time = time.time()

    # 批量处理
    for img_file in tqdm(image_files, desc="处理图像"):
        try:
            # 读取图像
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"无法读取图像: {img_file}")
                processing_summary['failed'] += 1
                continue

            # 转换为灰度图
            if len(img.shape) == 3:
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                img_gray = img.copy()

            img_normalized = img_gray.astype(np.float32) / 255.0

            # 找到最优方法
            best_method, best_result, all_results = find_optimal_method(img_normalized)

            if best_result is None:
                print(f"图像 {img_file.name} 处理失败")
                processing_summary['failed'] += 1
                continue

            # 保存最佳结果
            output_filename = img_file.stem + "_best_binary" + img_file.suffix
            output_filepath = best_results_path / output_filename
            cv2.imwrite(str(output_filepath), best_result['binary_save'])

            # 统计方法使用情况
            method_key = f"{best_method['method_type']}_{best_method['method']}"
            processing_summary['method_usage'][method_key] = processing_summary['method_usage'].get(method_key, 0) + 1
            processing_summary['average_quality'] += best_result['quality_score']
            processing_summary['successful'] += 1

            # 保存对比图（可选）
            if save_comparison:
                create_comparison_image(img_normalized, all_results, img_file.stem, comparison_path)

            # 保存详细统计（可选）
            if save_statistics:
                save_detailed_statistics(img_file.stem, best_result, all_results, statistics_path)

            # 记录结果
            processing_summary['results'].append({
                'filename': img_file.name,
                'best_method': best_method,
                'quality_score': best_result['quality_score'],
                'metrics': best_result['metrics']
            })

        except Exception as e:
            print(f"处理图像 {img_file.name} 时出错: {e}")
            processing_summary['failed'] += 1
            continue

    # 计算处理时间和平均质量
    processing_summary['processing_time'] = time.time() - start_time
    if processing_summary['successful'] > 0:
        processing_summary['average_quality'] /= processing_summary['successful']

    # 保存处理摘要
    summary_file = output_path / "processing_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(processing_summary, f, indent=2, ensure_ascii=False, default=str)

    # 打印处理结果
    print("\n" + "=" * 60)
    print("批量处理完成!")
    print("=" * 60)
    print(f"总图像数: {processing_summary['total_images']}")
    print(f"成功处理: {processing_summary['successful']}")
    print(f"处理失败: {processing_summary['failed']}")
    print(f"平均质量分数: {processing_summary['average_quality']:.4f}")
    print(f"总处理时间: {processing_summary['processing_time']:.2f} 秒")
    print(f"平均每张用时: {processing_summary['processing_time'] / processing_summary['total_images']:.2f} 秒")
    print("\n方法使用统计:")
    for method, count in processing_summary['method_usage'].items():
        percentage = (count / processing_summary['successful']) * 100
        print(f"  {method}: {count} 次 ({percentage:.1f}%)")
    print(f"\n结果保存在: {output_folder}")
    print("=" * 60)

    return processing_summary


def create_comparison_image(original_img, all_results, filename_stem, output_path):
    """
    创建所有方法的对比图像
    """
    if not all_results:
        return

    # 选择前6个最佳结果
    sorted_results = sorted(all_results, key=lambda x: x['quality_score'], reverse=True)[:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'二值化方法对比 - {filename_stem}', fontsize=16)

    for i, result in enumerate(sorted_results):
        row = i // 3
        col = i % 3

        ax = axes[row, col]
        ax.imshow(result['binary_img'], cmap='gray')

        method_config = result['method_config']
        title = f"{method_config['method_type'].title()} - {method_config['method'].title()}"
        if 'sensitivity' in method_config:
            title += f"\n敏感度: {method_config['sensitivity']}"
        title += f"\n质量分数: {result['quality_score']:.3f}"

        ax.set_title(title, fontsize=10)
        ax.axis('off')

        # 为最佳结果添加绿色边框
        if i == 0:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('green')
                spine.set_linewidth(3)

    # 如果结果少于6个，隐藏多余的子图
    for i in range(len(sorted_results), 6):
        row = i // 3
        col = i % 3
        axes[row, col].axis('off')

    plt.tight_layout()
    comparison_file = output_path / f"{filename_stem}_comparison.png"
    plt.savefig(comparison_file, dpi=150, bbox_inches='tight')
    plt.close()


def save_detailed_statistics(filename_stem, best_result, all_results, output_path):
    """
    保存详细的统计信息
    """
    stats = {
        'filename': filename_stem,
        'best_method': best_result['method_config'],
        'best_quality_score': best_result['quality_score'],
        'best_metrics': best_result['metrics'],
        'all_methods': []
    }

    for result in all_results:
        method_stats = {
            'method_config': result['method_config'],
            'quality_score': result['quality_score'],
            'metrics': result['metrics']
        }
        stats['all_methods'].append(method_stats)

    # 按质量分数排序
    stats['all_methods'].sort(key=lambda x: x['quality_score'], reverse=True)

    stats_file = output_path / f"{filename_stem}_statistics.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)


# 使用示例
if __name__ == "__main__":
    # 单张图像处理示例
    print("=== 单张图像处理示例 ===")

    # 读取单张图像
    img_path = "image1-1_result.jpg"
    img = cv2.imread(img_path)

    if img is None:
        # 创建示例图像
        print("未找到图像，创建示例预处理图像...")
        img = np.zeros((400, 400), dtype=np.float32)
        img += 0.8
        cv2.line(img, (50, 50), (350, 100), 0.2, 5)
        cv2.line(img, (100, 150), (300, 200), 0.15, 3)
        cv2.line(img, (150, 250), (380, 300), 0.25, 4)
        cv2.line(img, (80, 300), (200, 350), 0.3, 2)
        noise = np.random.normal(0, 0.05, img.shape)
        img += noise
        img = np.clip(img, 0, 1)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img.astype(np.float32) / 255.0

    # 自动找最优方法
    best_method, best_result, all_results = find_optimal_method(img)
    if best_result:
        print(f"最优方法: {best_method}")
        print(f"质量分数: {best_result['quality_score']:.4f}")

        # 显示最优结果
        binary_img, save_img, info = advanced_binarization(img, **best_method)

        # 保存结果
        cv2.imwrite("single_best_result.jpg", save_img)
        print("单张图像最优结果已保存为 'single_best_result.jpg'")

    # 批量处理示例
    print("\n=== 批量处理示例 ===")
    print("请设置输入和输出文件夹路径:")

    # 设置文件夹路径（请根据实际情况修改）
    input_folder = "input_images"  # 输入图像文件夹
    output_folder = "output_results"  # 输出结果文件夹

    # 检查输入文件夹是否存在
    if os.path.exists(input_folder):
        print(f"开始批量处理文件夹: {input_folder}")

        # 执行批量处理
        summary = batch_process_images(
            input_folder=input_folder,
            output_folder=output_folder,
            save_comparison=True,  # 保存对比图
            save_statistics=True  # 保存统计信息
        )

        if summary:
            print(f"批量处理完成！结果保存在: {output_folder}")
        else:
            print("批量处理失败！")
    else:
        print(f"输入文件夹 '{input_folder}' 不存在")
        print("请创建输入文件夹并放入图像文件，或修改代码中的文件夹路径")

        # 创建示例文件夹结构
        print("\n创建示例文件夹结构...")
        os.makedirs(input_folder, exist_ok=True)
        print(f"已创建文件夹: {input_folder}")
        print(f"请将待处理的图像放入该文件夹，然后重新运行程序")