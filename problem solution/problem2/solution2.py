#问题2："正弦状"裂隙的定量分析建模 - 最终优化版
#描述：本程序用于对给定的图像进行正弦状裂隙的量化分析，并返回结果。
#导入模块
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, differential_evolution
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')
import sys
import io
# 解决cv2.imread无法读取中文路径的问题/可注释然后将路径改为英文
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

plt.rcParams['font.sans-serif'] = ['DejaVu', 'Sans', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

Pi = 3.141592653589793#定义圆周率
#读取文件路径
def cv_imread(filePath):

    try:
        img_pil = Image.open(filePath)
        img_array = np.array(img_pil)
        if len(img_array.shape) == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        return img_bgr
    except Exception as e:
        print(f"读取图像失败: {e}")
        return None


#优化的正弦状裂隙分析器
class OptimizedSinusoidalAnalyzer:

    def __init__(self, dpi=65.73, borehole_diameter=30):        #分析器初始化

        self.dpi = dpi
        self.borehole_diameter = borehole_diameter
        self.borehole_circumference = Pi* borehole_diameter  # 展开图周长


        self.pixel_to_mm = 25.4 / dpi  # 像素到毫米的转换比例，1英寸 = 25.4mm

        # 降低约束条件以获得更多识别结果
        self.min_sinusoidal_length = 20   # 降低最小长度要求
        self.amplitude_threshold = 1.0    # 降低振幅阈值
        self.r_squared_threshold = 0.15   # 降低拟合优度要求

    def extract_crack_features(self, photo): #提取图像中的裂隙特征

        if len(photo.shape) == 3:
            gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        else:
            gray = photo.copy()

        # 增强对比度
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        # 使用多种方法检测线性特征
        # 方法1: Canny边缘检测
        edges = cv2.Canny(enhanced, 20, 60)

        # 方法2: 形态学操作检测线性结构
        # 水平线检测
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        morph_h = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel_h)

        # 垂直线检测
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        morph_v = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel_v)

        # 结合所有检测结果
        combined = cv2.bitwise_or(edges, morph_h)
        combined = cv2.bitwise_or(combined, morph_v)

        # 形态学闭运算连接断开的线条
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)

        return combined, enhanced

    def extract_line_segments(self, binaryImage):
        # 使用霍夫线变换检测线段
        lines = cv2.HoughLinesP(binaryImage, 1, np.pi/180, threshold=30,
                               minLineLength=50, maxLineGap=10)

        lineSegments = []#将线段切片保存为列表
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]

                # 生成线段上的点
                length = max(abs(x2-x1), abs(y2-y1))
                if length > 0:
                    points = []
                    for t in np.linspace(0, 1, max(10, length//5)):
                        x = x1 + t * (x2 - x1)
                        y = y1 + t * (y2 - y1)
                        # 转换为毫米坐标
                        x_mm = x * self.pixel_to_mm
                        y_mm = y * self.pixel_to_mm
                        points.append([x_mm, y_mm])

                    if len(points) >= 10:
                        lineSegments.append(np.array(points))

        # 如果霍夫线变换没有检测到足够的线段，使用轮廓检测
        if len(lineSegments) < 3:
            contours, _ = cv2.findContours(binaryImage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if len(contour) >= 10:
                    # 将轮廓的像素坐标转换为毫米坐标
                    points = []
                    for point in contour:
                        x_mm = point[0][0] * self.pixel_to_mm
                        y_mm = point[0][1] * self.pixel_to_mm
                        points.append([x_mm, y_mm])

                    points = np.array(points)
                    # 计算轮廓的几何特征
                    x_range = np.max(points[:, 0]) - np.min(points[:, 0])
                    y_range = np.max(points[:, 1]) - np.min(points[:, 1])

                    # 保留可能的线性特征
                    if x_range > self.min_sinusoidal_length or y_range > self.min_sinusoidal_length:
                        lineSegments.append(points)

        return lineSegments

    def sinusoidal_function(self, x, R, P, beta, C):

        return R * np.sin(2 * np.pi / P * x + beta) + C# 正弦函数

    def fit_sinusoidal_curve(self, points):
        """拟合正弦曲线参数 - 宽松版本"""
        if len(points) < 8:  # 降低最小点数要求
            return None

        # 按x坐标排序
        sorted_indices = np.argsort(points[:, 0])
        x_data = points[sorted_indices, 0]
        y_data = points[sorted_indices, 1]

        # 处理重复的x值
        unique_x, indices = np.unique(x_data, return_inverse=True)
        if len(unique_x) < 5:
            return None

        # 对重复的x值取平均
        averaged_y = np.zeros(len(unique_x))
        for i in range(len(unique_x)):
            mask = indices == i
            averaged_y[i] = np.mean(y_data[mask])

        x_data = unique_x
        y_data = averaged_y

        try:
            # 计算数据范围
            x_range = np.max(x_data) - np.min(x_data)
            y_range = np.max(y_data) - np.min(y_data)

            if x_range <= 0:
                return None

            # 更宽松的参数边界
            R_bounds = (0.1, max(y_range * 2, 20.0))          # 振幅
            P_bounds = (10.0, max(x_range * 2, 200.0))        # 周期
            beta_bounds = (-2*np.pi, 2*np.pi)                 # 相位
            C_bounds = (np.min(y_data) - y_range, np.max(y_data) + y_range)  # 中心线

            bounds = [R_bounds, P_bounds, beta_bounds, C_bounds]

            # 目标函数
            def objective(para):
                R, P, beta, C = para
                try:
                    if P <= 0 or R < 0:
                        return 1e10
                    predicted = self.sinusoidal_function(x_data, R, P, beta, C)
                    if not np.all(np.isfinite(predicted)):
                        return 1e10
                    mse = np.mean((y_data - predicted) ** 2)
                    return mse
                except:
                    return 1e10

            # 差分进化算法
            result = differential_evolution(
                objective,
                bounds,
                maxiter=200,  # 迭代次数：测试时减小该变量
                seed=42,#种子
                atol=1e-3,
                tol=1e-3
            )

            if result.success:
                R_opt, P_opt, beta_opt, C_opt = result.x

                # 计算拟合优度
                y_pred = self.sinusoidal_function(x_data, R_opt, P_opt, beta_opt, C_opt)
                ss_res = np.sum((y_data - y_pred) ** 2)
                ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                # 宽松的接受条件
                if r_squared > self.r_squared_threshold and abs(R_opt) >= self.amplitude_threshold:
                    return {
                        'R': abs(R_opt),
                        'P': abs(P_opt),
                        'beta': beta_opt % (2 * np.pi),
                        'C': C_opt,
                        'r_squared': r_squared,
                        'x_data': x_data,
                        'y_data': y_data,
                        'y_pred': y_pred
                    }

        except Exception as e:
            print(f"拟合过程出错: {e}")

        return None

    def analyze_image(self, imagePath): #分析图像中的正弦状裂隙

        photo = cv_imread(imagePath)
        if photo is None:
            return None

        print(f"分析图像: {os.path.basename(imagePath)}")
        print(f"图像尺寸: {photo.shape}")

        # 提取裂隙特征
        binaryImage, enhanced = self.extract_crack_features(photo)

        # 提取线段
        lineSegments = self.extract_line_segments(binaryImage)
        print(f"提取到 {len(lineSegments)} 条线段")

        # 拟合正弦参数
        sinusoidal_fits = []
        for i, segment in enumerate(lineSegments):
            fit_result = self.fit_sinusoidal_curve(segment)
            if fit_result is not None:
                fit_result['crack_id'] = len(sinusoidal_fits) + 1
                sinusoidal_fits.append(fit_result)
                print(f"裂隙 {fit_result['crack_id']}: R={fit_result['R']:.2f}mm, "
                      f"P={fit_result['P']:.2f}mm, β={fit_result['beta']:.3f}rad, "
                      f"C={fit_result['C']:.2f}mm, R²={fit_result['r_squared']:.3f}")

        return {
            'image_name': os.path.basename(imagePath),
            'original_image': photo,
            'binary_image': binaryImage,
            'enhanced_image': enhanced,
            'line_segments': lineSegments,
            'sinusoidal_fits': sinusoidal_fits
        }

    def visualize_results(self, result, outputDir):
        if result is None:
            return

        image_name = result['image_name']
        base_name = image_name.replace('.jpg', '')

        # 创建更多子图
        fig = plt.figure(figsize=(20, 15))

        # 原始图像
        ax1 = plt.subplot(2, 4, 1)
        if len(result['original_image'].shape) == 3:
            ax1.imshow(cv2.cvtColor(result['original_image'], cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(result['original_image'], cmap='gray')
        ax1.set_title(f'Original Image')
        ax1.axis('off')

        # 增强图像
        ax2 = plt.subplot(2, 4, 2)
        ax2.imshow(result['enhanced_image'], cmap='gray')
        ax2.set_title('Contrast Enhancement')
        ax2.axis('off')

        # 二值化结果
        ax3 = plt.subplot(2, 4, 3)
        ax3.imshow(result['binary_image'], cmap='gray')
        ax3.set_title('Feature Extraction')
        ax3.axis('off')

        # 检测到的线段（散点图）
        ax4 = plt.subplot(2, 4, 4)
        if len(result['line_segments']) > 0:
            for i, segment in enumerate(result['line_segments'][:5]):
                color = plt.cm.Set1(i / 10)
                ax4.scatter(segment[:, 0], segment[:, 1], c=[color],
                            label=f'line{i + 1}', alpha=0.7, s=10)
            ax4.set_xlabel('x (mm)')
            ax4.set_ylabel('y (mm)')
            ax4.set_title(f'Detect line({len(result["line_segments"])})')
            if len(result['line_segments']) <= 5:
                ax4.legend()
            ax4.grid(True, alpha=0.3)

        # 正弦拟合结果（散点+曲线）
        ax5 = plt.subplot(2, 4, 5)
        if len(result['sinusoidal_fits']) > 0:
            for i, fit in enumerate(result['sinusoidal_fits'][:3]):
                color = plt.cm.Set1(i / 10)
                ax5.scatter(fit['x_data'], fit['y_data'], c=[color],
                            alpha=0.7, s=15, label=f'Crack {fit["crack_id"]} Data')
                ax5.plot(fit['x_data'], fit['y_pred'], color=color,
                         linewidth=2, linestyle='--',
                         label=f'Crack {fit["crack_id"]} Fitting')
            ax5.set_xlabel('x (mm)')
            ax5.set_ylabel('y (mm)')
            ax5.set_title('Sinusoidal Fitting')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        else:
            ax5.text(0.5, 0.5, 'No sinusoidal cracks detected',
                     ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Sinusoidal Fitting')

        # 参数展示
        ax6 = plt.subplot(2, 4, 6)
        if len(result['sinusoidal_fits']) > 0:
            param_text = ""
            for fit in result['sinusoidal_fits'][:3]:
                param_text += f"Crack {fit['crack_id']}:\n"
                param_text += f"R={fit['R']:.2f}mm, P={fit['P']:.2f}mm\n"
                param_text += f"β={fit['beta']:.3f}rad, C={fit['C']:.2f}mm\n"
                param_text += f"R²={fit['r_squared']:.3f}\n\n"
            ax6.text(0.1, 0.9, param_text, transform=ax6.transAxes,
                     fontsize=9, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        ax6.set_title('Fitting Parameters')
        ax6.axis('off')

        # 增加直方图显示振幅分布
        ax7 = plt.subplot(2, 4, 7)
        if len(result['sinusoidal_fits']) > 0:
            amplitudes = [fit['R'] for fit in result['sinusoidal_fits']]
            ax7.hist(amplitudes, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
            ax7.set_xlabel('Amplitude R (mm)')
            ax7.set_ylabel('Frequency')
            ax7.set_title('Amplitude Distribution')
            ax7.grid(True, alpha=0.3)

        # 增加周期分布图
        ax8 = plt.subplot(2, 4, 8)
        if len(result['sinusoidal_fits']) > 0:
            periods = [fit['P'] for fit in result['sinusoidal_fits']]
            ax8.hist(periods, bins=10, alpha=0.7, color='lightcoral', edgecolor='black')
            ax8.set_xlabel('Period P (mm)')
            ax8.set_ylabel('Frequency')
            ax8.set_title('Period Distribution')
            ax8.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图像
        output_path = os.path.join(outputDir, f'{base_name}_enhanced.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"已将增强分析结果保存到: {output_path}")

    def create_statistics_charts(self, all_results, outputDir):
        """创建统计分析图表"""

        # 收集所有裂隙数据
        all_amplitudes = []
        all_periods = []
        all_r_squared = []

        for result in all_results:
            if result and len(result['sinusoidal_fits']) > 0:
                for fit in result['sinusoidal_fits']:
                    all_amplitudes.append(fit['R'])
                    all_periods.append(fit['P'])
                    all_r_squared.append(fit['r_squared'])

        if not all_amplitudes:
            return

        # 创建统计图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 振幅分布直方图
        axes[0, 0].hist(all_amplitudes, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_xlabel('Amplitude R (mm)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Amplitudes')
        axes[0, 0].grid(True, alpha=0.3)

        # 周期分布直方图
        axes[0, 1].hist(all_periods, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[0, 1].set_xlabel('Period P (mm)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Periods')
        axes[0, 1].grid(True, alpha=0.3)

        # 拟合优度分布
        axes[1, 0].hist(all_r_squared, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('R² Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of R² Values')
        axes[1, 0].grid(True, alpha=0.3)

        # 散点图：振幅 vs 周期
        axes[1, 1].scatter(all_amplitudes, all_periods, alpha=0.6, color='purple')
        axes[1, 1].set_xlabel('Amplitude R (mm)')
        axes[1, 1].set_ylabel('Period P (mm)')
        axes[1, 1].set_title('Amplitude vs Period')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        stats_path = os.path.join(outputDir, 'statistics_analysis.png')
        plt.savefig(stats_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"统计分析图表已保存到: {stats_path}")
def create_results_table(all_results):
    """创建结果汇总表"""
    table_data = []

    for result in all_results:
        if result is None:
            continue

        image_name = result['image_name']

        if len(result['sinusoidal_fits']) == 0:
            table_data.append({
                '图像编号': image_name,
                '裂隙编号': '-',
                '振幅R(mm)': '-',
                '周期P(mm)': '-',
                '相位β(rad)': '-',
                '中心线位置C(mm)': '-'
            })
        else:
            for fit in result['sinusoidal_fits']:
                table_data.append({
                    '图像编号': image_name,
                    '裂隙编号': f"裂隙{fit['crack_id']}",
                    '振幅R(mm)': f"{fit['R']:.2f}",
                    '周期P(mm)': f"{fit['P']:.2f}",
                    '相位β(rad)': f"{fit['beta']:.3f}",
                    '中心线位置C(mm)': f"{fit['C']:.2f}"
                })

    return pd.DataFrame(table_data)
#更多的可视化图表
def visualize_results(self, result, outputDir):# 可视化分析结果，图片分析

        if result is None:
            return

        image_name = result['image_name']
        base_name = image_name.replace('.jpg', '')

        # 创建图形
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 原始图像
        if len(result['original_image'].shape) == 3:
            axes[0, 0].imshow(cv2.cvtColor(result['original_image'], cv2.COLOR_BGR2RGB))
        else:
            axes[0, 0].imshow(result['original_image'], cmap='gray')
        axes[0, 0].set_title(f'Original Image: {image_name}')
        axes[0, 0].axis('off')

        # 增强图像
        axes[0, 1].imshow(result['enhanced_image'], cmap='gray')
        axes[0, 1].set_title('Contrast Enhancement')
        axes[0, 1].axis('off')

        # 二值化结果
        axes[0, 2].imshow(result['binary_image'], cmap='gray')
        axes[0, 2].set_title('Feature Extraction')
        axes[0, 2].axis('off')

        # 检测到的线段
        if len(result['line_segments']) > 0:
            for i, segment in enumerate(result['line_segments'][:5]):  # 最多显示5条
                color = plt.cm.Set1(i / 10)
                axes[1, 0].scatter(segment[:, 0], segment[:, 1], c=[color],
                                 label=f'line{i+1}', alpha=0.7, s=10)

            axes[1, 0].set_xlabel('x (mm)')
            axes[1, 0].set_ylabel('y (mm)')
            axes[1, 0].set_title(f'Detect line({len(result["line_segments"])})')
            if len(result['line_segments']) <= 5:
                axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 正弦拟合结果
        if len(result['sinusoidal_fits']) > 0:
            for i, fit in enumerate(result['sinusoidal_fits'][:3]):  # 最多显示3个拟合结果
                color = plt.cm.Set1(i / 10)

                # 原始数据
                axes[1, 1].scatter(fit['x_data'], fit['y_data'], c=[color],
                                 alpha=0.7, s=15, label=f'Crack {fit["crack_id"]} Data')

                # 拟合曲线
                axes[1, 1].plot(fit['x_data'], fit['y_pred'], color=color,
                               linewidth=2, linestyle='--',
                               label=f'Crack {fit["crack_id"]} Fitting')

            axes[1, 1].set_xlabel('x (mm)')
            axes[1, 1].set_ylabel('y (mm)')
            axes[1, 1].set_title('Result of Sin_Fitting')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

            # 参数展示
            param_text = ""
            for fit in result['sinusoidal_fits'][:3]:
                param_text += f"Crack: {fit['crack_id']}:\n"
                param_text += f"R={fit['R']:.2f}mm, P={fit['P']:.2f}mm\n"
                param_text += f"β={fit['beta']:.3f}rad, C={fit['C']:.2f}mm\n"
                param_text += f"R²={fit['r_squared']:.3f}\n\n"

            axes[1, 2].text(0.1, 0.9, param_text, transform=axes[1, 2].transAxes,
                           fontsize=10, verticalalignment='top',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            axes[1, 2].set_title('Fitting Params')
            axes[1, 2].axis('off')

        else:
            axes[1, 1].text(0.5, 0.5, 'Undetected sin_Crack',
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Result of Fitting')
            axes[1, 2].axis('off')

        plt.tight_layout()

        # 保存图像
        output_path = os.path.join(outputDir, f'{base_name}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"已将分析结果保存到: {output_path}")





#主函数
def main():


    # 初始化分析器
    analyzer = OptimizedSinusoidalAnalyzer()

    # 创建输出目录
    output_dir = "result2"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"指定目录不存在，创建输出目录: {output_dir}………………")

    # 获取img2文件夹（待聚类分析的图像）中的所有图像
    attachment2_dir = "img2"

    if not os.path.exists(attachment2_dir):
        print(f"未找到目录 {attachment2_dir}")
        return

    # 获取所有JPG文件
    image_files = []
    for file in os.listdir(attachment2_dir):
        if file.lower().endswith('.jpg'):
            image_files.append(file)

    image_files.sort()
    print(f"找到 {len(image_files)} 个图像文件")


    all_results = [] # 对所有图像进行分析
    for img_file in image_files:
        input_path = os.path.join(attachment2_dir, img_file)
        try:
            result = analyzer.analyze_image(input_path)
            if result is not None:
                all_results.append(result)
                analyzer.visualize_results(result, output_dir)# 可视化结果
        except Exception as e:
            print(f"处理图像 {img_file} 时出错: {e}")
            import traceback
            traceback.print_exc()

    # 创建结果汇总表
    results_table = create_results_table(all_results)

    # 保存表格
    table_path = os.path.join(output_dir, "正弦状裂隙定量分析最终结果.csv")
    results_table.to_csv(table_path, index=False, encoding='utf-8-sig')
    print(f"\n结果汇总表已保存: {table_path}")

    # 打印表格
    print("\n表1 正弦状裂隙的定量分析建模结果汇总")
    print("="*85)
    for _, row in results_table.iterrows():
        print(f"{row['图像编号']:12} | {row['裂隙编号']:8} | {row['振幅R(mm)']:10} | "
              f"{row['周期P(mm)']:10} | {row['相位β(rad)']:12} | {row['中心线位置C(mm)']:15}")

    # 重点图像分析统计
    key_images = ["图2-1.jpg", "图2-2.jpg", "图2-3.jpg"]
    print(f"\n重点图像分析统计:")
    for key_img in key_images:
        key_result = None
        for result in all_results:
            if result['image_name'] == key_img:
                key_result = result
                break

        if key_result is not None:
            print(f"\n{key_img}:")
            if len(key_result['sinusoidal_fits']) == 0:
                print(f"  检测到 {len(key_result['line_segments'])} 条线段，但未能拟合出符合阈值的正弦状特征")
                print("  可能原因：线段的线性特征不够明显或不符合正弦函数形状")
            else:
                for fit in key_result['sinusoidal_fits']:
                    print(f"  裂隙{fit['crack_id']}: R={fit['R']:.2f}mm, "
                          f"P={fit['P']:.2f}mm, β={fit['beta']:.3f}rad, "
                          f"C={fit['C']:.2f}mm, R²={fit['r_squared']:.3f}")

    # 统计信息
    total_cracks = sum(len(result['sinusoidal_fits']) for result in all_results)
    print(f"\n算法统计信息:")
    print(f"总共处理了 {len(all_results)}张图像")
    print(f"检测到 {total_cracks}条正弦状裂隙")
    print(f"平均检测正弦状裂隙数: {total_cracks/len(all_results):.1f} ")
    # 生成统计分析图表
    analyzer.create_statistics_charts(all_results, output_dir)
    analyzer.visualize_results(all_results, output_dir)



if __name__ == "__main__":
    main()