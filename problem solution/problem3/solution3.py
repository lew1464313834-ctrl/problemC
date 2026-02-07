#导入模块
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import interpolate
from skimage import morphology
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# 设置输出图像字体
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei Sharp', 'Times new roman', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def cv_imread(file_path):
    try:
        img_pil = Image.open(file_path)
        img_array = np.array(img_pil)
        if len(img_array.shape) == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        return img_bgr
    except Exception as e:
        print(f"读取图像失败: {e}")
        return None

class ComplexCrackJRCAnalyzer:
    """复杂裂隙定量分析与JRC计算器"""

    def __init__(self, dpi=65.73, y0=0):
        """
        初始化分析器

        参数:
            dpi: 图像分辨率 (点/英寸)
            y0: 轴向起始深度 (mm)
        """
        self.dpi = dpi
        self.y0 = y0
        # Q3-2: 像素到毫米转换比例
        self.s_mm = 25.4 / dpi  # 像素到毫米转换系数

        # JRC计算参数 (基于题设式2: JRC = 32.2 + 32.47 * log10(Z2))
        self.alpha = 32.2
        self.beta = 32.47

    def extract_crack_mask(self, image):
        """提取裂隙二值掩膜"""
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 增强对比度 - 使用CLAHE算法
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        # 自适应阈值获得掩膜 - 分离前景和背景
        binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 11, 2)

        # 形态学操作去噪 - 开运算去除小噪点，闭运算填充小孔洞
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return binary // 255  # 转换为0-1掩膜

    def skeleton_extraction(self, mask):
        """
        Q3-1: 裂隙中心线的数学对象（从掩膜到骨架）
        实现骨架化算法: S = Skel(M)
        """
        # 使用skimage的骨架化算法提取单像素宽的中心线
        skeleton = morphology.skeletonize(mask.astype(bool))
        return skeleton.astype(np.uint8)

    def pixel_to_mm_mapping(self, skeleton):
        """
        Q3-2: 像素到毫米与轴向参考映射
        坐标变换: x_i = s_mm * u_i, y_i = y0 + s_mm * v_i
        """
        # 提取骨架点的像素坐标
        y_coords, x_coords = np.where(skeleton > 0)

        if len(x_coords) == 0:
            return np.array([]), np.array([])

        # 转换为毫米坐标系
        x_mm = self.s_mm * x_coords  # x方向毫米坐标
        y_mm = self.y0 + self.s_mm * y_coords  # y方向毫米坐标（加上起始深度）

        return x_mm, y_mm

    def arc_length_reparameterization(self, x_coords, y_coords):
        """
        Q3-3 & Q3-4: 按弧长重参数化与等弧长重采样
        计算累计弧长并进行等弧长重采样以消除采样偏差
        """
        if len(x_coords) < 2:
            return x_coords, y_coords, np.array([])

        # 按x坐标排序（适应水平延伸的裂隙）
        sort_indices = np.argsort(x_coords)
        x_sorted = x_coords[sort_indices]
        y_sorted = y_coords[sort_indices]

        # Q3-4: 计算离散弧长
        # Δs_i = √[(x_{i+1}-x_i)² + (y_{i+1}-y_i)²]
        dx = np.diff(x_sorted)
        dy = np.diff(y_sorted)
        delta_s = np.sqrt(dx**2 + dy**2)  # 相邻点间的弧长

        # 计算累计弧长: s_k = Σ_{i=1}^{k-1} Δs_i
        s = np.concatenate([[0], np.cumsum(delta_s)])
        total_length = s[-1]

        if total_length == 0:
            return x_sorted, y_sorted, s

        # 等弧长重采样: h = L/(N-1)
        n_samples = min(len(x_sorted), 100)  # 限制采样点数以提高性能
        s_uniform = np.linspace(0, total_length, n_samples)

        # 插值得到等弧长点
        try:
            f_x = interpolate.interp1d(s, x_sorted, kind='linear', fill_value='extrapolate')
            f_y = interpolate.interp1d(s, y_sorted, kind='linear', fill_value='extrapolate')

            x_resampled = f_x(s_uniform)
            y_resampled = f_y(s_uniform)

            return x_resampled, y_resampled, s_uniform

        except Exception as e:
            print(f"弧长重采样失败: {e}")
            return x_sorted, y_sorted, s

    def detrend_spline(self, x_coords, y_coords):
        """
        Q3-5: 趋势项去除（把"形状"与"粗糙"解耦）
        使用多项式去除大尺度趋势，保留粗糙度信息
        """
        if len(x_coords) < 4:
            return y_coords, np.zeros_like(y_coords)

        try:
            # 使用2次多项式拟合趋势项（简化版，性能更好）
            poly_coeffs = np.polyfit(x_coords, y_coords, 2)
            y_trend = np.polyval(poly_coeffs, x_coords)  # 趋势项 f̂(x_k)
            y_residual = y_coords - y_trend  # 残差项 y^res_k = y_k - f̂(x_k)

            return y_trend, y_residual

        except Exception as e:
            print(f"趋势去除失败: {e}")
            # 备用方案：使用均值去趋势
            y_mean = np.mean(y_coords)
            return np.full_like(y_coords, y_mean), y_coords - y_mean

    # Q3-6: 均匀x采样下的Z2指标
    # 计算公式: Z₂ = √[1/L Σ((y^res_{k+1} - y^res_k)/(x_{k+1} - x_k))² * (x_{k+1} - x_k)]
    def calculate_z2_uniform_x(self, x_coords, y_residual):

        if len(x_coords) < 2:
            return 0.0

        # 计算x方向的差分
        dx = np.diff(x_coords)  # x_{k+1} - x_k
        dy_res = np.diff(y_residual)  # y^res_{k+1} - y^res_k

        # 避免除零错误
        valid_mask = dx != 0
        if not np.any(valid_mask):
            return 0.0

        dx_valid = dx[valid_mask]
        dy_res_valid = dy_res[valid_mask]

        # 计算斜率平方: ((y^res_{k+1} - y^res_k)/(x_{k+1} - x_k))²
        slopes_squared = (dy_res_valid / dx_valid) ** 2

        # 总长度
        L = x_coords[-1] - x_coords[0]
        if L <= 0:
            return 0.0

        # Z2计算
        z2 = np.sqrt(np.sum(slopes_squared * dx_valid) / L)

        return z2
        # Q3-7: 等弧长采样下的Z2
        # 计算公式: Z₂^(s) = √[1/L Σ((ỹ_{k+1} - ỹ_k)/h)² * h]
    def calculate_z2_uniform_arc(self, y_residual, arc_length):

        if len(y_residual) < 2 or len(arc_length) < 2:
            return 0.0

        # 弧长步长
        h = np.diff(arc_length)  # 等弧长步长
        dy_res = np.diff(y_residual)  # 残差差分

        # 避免除零
        valid_mask = h != 0
        if not np.any(valid_mask):
            return 0.0

        h_valid = h[valid_mask]
        dy_res_valid = dy_res[valid_mask]

        # 计算斜率平方
        slopes_squared = (dy_res_valid / h_valid) ** 2

        # 总弧长
        L = arc_length[-1] - arc_length[0]
        if L <= 0:
            return 0.0

        # Z2计算
        z2_s = np.sqrt(np.sum(slopes_squared * h_valid) / L)

        return z2_s

    # Q3-10: 曲率计算
    # 计算公式: κ(s) = |x'(s)y''(s) - y'(s)x''(s)| / (x'(s)² + y'(s)²)^(3/2)
    def calculate_curvature(self, x_coords, y_coords):

        if len(x_coords) < 3:
            return np.zeros(len(x_coords))

        # 使用中心差分计算一阶和二阶导数
        dx_dt = np.gradient(x_coords)  # x'(s)
        dy_dt = np.gradient(y_coords)  # y'(s)
        d2x_dt2 = np.gradient(dx_dt)   # x''(s)
        d2y_dt2 = np.gradient(dy_dt)   # y''(s)

        # 计算曲率
        numerator = np.abs(dx_dt * d2y_dt2 - dy_dt * d2x_dt2)  # |x'y'' - y'x''|
        denominator = (dx_dt**2 + dy_dt**2)**(3/2)             # (x'² + y'²)^(3/2)

        # 避免除零错误
        curvature = np.divide(numerator, denominator,
                             out=np.zeros_like(numerator),
                             where=denominator!=0)

        return curvature
        # Q3-11: 曲率加权的粗糙度指标
        # 计算公式: Z₂,w = √[1/Σw_k*Δχ_k * Σw_k*(Δy^res_k/Δχ_k)²*Δχ_k]
        # 权重: w_k ∝ 1 + η*κ_k
    def calculate_z2_curvature_weighted(self, x_coords, y_residual, eta=0.5):

        if len(x_coords) < 3:
            return 0.0

        # 计算曲率用于加权
        curvature = self.calculate_curvature(x_coords, np.zeros_like(x_coords))

        # Q3-10: 曲率权重 w_k ∝ 1 + η*κ_k
        # 对差分点的权重（长度比原数组少1）
        weights = 1 + eta * curvature[:-1]
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)  # 归一化
        else:
            weights = np.ones_like(weights) / len(weights)

        # 计算差分
        dx = np.diff(x_coords)
        dy_res = np.diff(y_residual)

        # 避免除零
        valid_mask = dx != 0
        if not np.any(valid_mask):
            return 0.0

        dx_valid = dx[valid_mask]
        dy_res_valid = dy_res[valid_mask]
        weights_valid = weights[valid_mask]

        # 加权Z2计算
        slopes_squared = (dy_res_valid / dx_valid) ** 2
        weighted_sum = np.sum(weights_valid * slopes_squared * dx_valid)
        total_weighted_length = np.sum(weights_valid * dx_valid)

        if total_weighted_length <= 0:
            return 0.0

        z2_weighted = np.sqrt(weighted_sum / total_weighted_length)

        return z2_weighted
        # Q3-9: JRC的经验反演关系
        # 基于题设式(2): JRC = α + β * log₁₀(Z₂/Z₂,₀)
        # 其中 α = 32.2, β = 32.47
    def calculate_jrc(self, z2_value):
        if z2_value <= 0:
            return 0.0

        # 基于题设式(2): JRC = 32.2 + 32.47 * log₁₀(Z₂)
        jrc = self.alpha + self.beta * np.log10(z2_value)

        # JRC通常在0-20范围内，进行截断
        jrc = np.clip(jrc, 0, 20)

        return jrc

    def bootstrap_uncertainty(self, x_coords, y_coords, n_bootstrap=30):
        """
        Q3-12: Bootstrap不确定度评估
        计算JRC的置信区间来量化不确定性
        """
        if len(x_coords) < 5:
            return 0.0, 0.0, (0.0, 0.0)

        jrc_samples = []

        for _ in range(n_bootstrap):
            try:
                # 重采样：有放回抽样
                indices = np.random.choice(len(x_coords), size=len(x_coords), replace=True)
                x_boot = x_coords[indices]
                y_boot = y_coords[indices]

                # 重新排序
                sort_idx = np.argsort(x_boot)
                x_boot = x_boot[sort_idx]
                y_boot = y_boot[sort_idx]

                # 计算JRC
                _, y_res = self.detrend_spline(x_boot, y_boot)
                z2 = self.calculate_z2_uniform_x(x_boot, y_res)
                jrc = self.calculate_jrc(z2)
                jrc_samples.append(jrc)

            except Exception:
                continue

        if len(jrc_samples) == 0:
            return 0.0, 0.0, (0.0, 0.0)

        jrc_samples = np.array(jrc_samples)
        mean_jrc = np.mean(jrc_samples)      # 均值
        std_jrc = np.std(jrc_samples)        # 标准差

        # 95%置信区间
        ci_lower = np.percentile(jrc_samples, 2.5)
        ci_upper = np.percentile(jrc_samples, 97.5)

        return mean_jrc, std_jrc, (ci_lower, ci_upper)

    def analyze_crack_from_image(self, image):
        """分析单张图像中的复杂裂隙"""
        # Q3-1: 提取掩膜和骨架
        mask = self.extract_crack_mask(image)
        skeleton = self.skeleton_extraction(mask)

        # Q3-2: 像素到毫米映射
        x_mm, y_mm = self.pixel_to_mm_mapping(skeleton)

        if len(x_mm) < 5:
            return None

        # Q3-3,4: 弧长重参数化
        x_arc, y_arc, arc_length = self.arc_length_reparameterization(x_mm, y_mm)

        # Q3-5: 趋势去除
        y_trend, y_residual = self.detrend_spline(x_arc, y_arc)

        # Q3-6: 均匀x采样Z2
        z2_uniform_x = self.calculate_z2_uniform_x(x_arc, y_residual)

        # Q3-7: 等弧长采样Z2
        z2_uniform_arc = self.calculate_z2_uniform_arc(y_residual, arc_length)

        # Q3-11: 曲率加权Z2
        z2_curvature_weighted = self.calculate_z2_curvature_weighted(x_arc, y_residual)

        # Q3-9: JRC计算
        jrc_uniform_x = self.calculate_jrc(z2_uniform_x)
        jrc_uniform_arc = self.calculate_jrc(z2_uniform_arc)
        jrc_curvature_weighted = self.calculate_jrc(z2_curvature_weighted)

        # Q3-12: Bootstrap不确定度（简化版）
        jrc_mean, jrc_std, jrc_ci = self.bootstrap_uncertainty(x_arc, y_arc)

        # Q3-10: 曲率计算
        curvature = self.calculate_curvature(x_arc, y_arc)

        return {
            'mask': mask,
            'skeleton': skeleton,
            'coordinates': {
                'x_mm': x_mm,
                'y_mm': y_mm,
                'x_arc': x_arc,
                'y_arc': y_arc,
                'arc_length': arc_length
            },
            'detrend': {
                'y_trend': y_trend,
                'y_residual': y_residual
            },
            'z2_values': {
                'uniform_x': z2_uniform_x,
                'uniform_arc': z2_uniform_arc,
                'curvature_weighted': z2_curvature_weighted
            },
            'jrc_values': {
                'uniform_x': jrc_uniform_x,
                'uniform_arc': jrc_uniform_arc,
                'curvature_weighted': jrc_curvature_weighted,
                'bootstrap_mean': jrc_mean,
                'bootstrap_std': jrc_std,
                'bootstrap_ci': jrc_ci
            },
            'curvature': curvature
        }

    def visualize_analysis(self, result, image_name, output_dir):
        """可视化分析结果"""
        if result is None:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 原始掩膜
        axes[0, 0].imshow(result['mask'], cmap='gray')
        axes[0, 0].set_title('Fissure mask')
        axes[0, 0].axis('off')

        # 骨架提取
        axes[0, 1].imshow(result['skeleton'], cmap='gray')
        axes[0, 1].set_title('Scaffold extraction')
        axes[0, 1].axis('off')

        # 坐标变换结果
        coords = result['coordinates']
        axes[0, 2].scatter(coords['x_mm'], coords['y_mm'], c='blue', s=1, alpha=0.6)
        axes[0, 2].set_title('Pixels -> millimeter coordinates')
        axes[0, 2].set_xlabel('x (mm)')
        axes[0, 2].set_ylabel('y (mm)')
        axes[0, 2].grid(True, alpha=0.3)

        # 弧长重采样
        axes[1, 0].plot(coords['x_arc'], coords['y_arc'], 'r-', linewidth=1)
        axes[1, 0].set_title('Arc length resampling')
        axes[1, 0].set_xlabel('x (mm)')
        axes[1, 0].set_ylabel('y (mm)')
        axes[1, 0].grid(True, alpha=0.3)

        # 趋势去除
        detrend = result['detrend']
        axes[1, 1].plot(coords['x_arc'], coords['y_arc'], 'b-', label='原始', alpha=0.7)
        axes[1, 1].plot(coords['x_arc'], detrend['y_trend'], 'r-', label='趋势', linewidth=2)
        axes[1, 1].set_title('Trend removal')
        axes[1, 1].set_xlabel('x (mm)')
        axes[1, 1].set_ylabel('y (mm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # JRC比较
        jrc_vals = result['jrc_values']
        methods = ["etc. x sampling", "etc. arc length sampling", "curvature weighting"]
        jrc_results = [jrc_vals['uniform_x'], jrc_vals['uniform_arc'], jrc_vals['curvature_weighted']]

        bars = axes[1, 2].bar(methods, jrc_results, color=['blue', 'red', 'green'])
        axes[1, 2].set_title('Comparison of JRC calculation results')
        axes[1, 2].set_ylabel('JRC values')
        axes[1, 2].tick_params(axis='x', rotation=45)

        # 添加数值标签
        for bar, value in zip(bars, jrc_results):
            axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                           f'{value:.1f}', ha='center', va='bottom')

        plt.tight_layout()

        # 保存图像
        base_name = image_name.replace('.jpg', '')
        output_path = os.path.join(output_dir, f'复杂裂隙分析_{base_name}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"可视化结果已保存: {output_path}")
        #更多可视化内容
        def visualize_analysis_enhanced(self, result, image_name, output_dir):
            """Enhanced visualization of analysis results"""
            if result is None:
                return

            # Create larger subplot layout (3x4)
            fig = plt.figure(figsize=(24, 18))

            # Original mask
            ax1 = plt.subplot(3, 4, 1)
            ax1.imshow(result['mask'], cmap='gray')
            ax1.set_title('Fissure Mask')
            ax1.axis('off')

            # Skeleton extraction
            ax2 = plt.subplot(3, 4, 2)
            ax2.imshow(result['skeleton'], cmap='gray')
            ax2.set_title('Skeleton Extraction')
            ax2.axis('off')

            # Coordinate transformation result
            ax3 = plt.subplot(3, 4, 3)
            coords = result['coordinates']
            scatter = ax3.scatter(coords['x_mm'], coords['y_mm'], c=coords['y_mm'],
                                  cmap='viridis', s=1, alpha=0.6)
            ax3.set_title('Pixel to Millimeter Coordinates')
            ax3.set_xlabel('x (mm)')
            ax3.set_ylabel('y (mm)')
            plt.colorbar(scatter, ax=ax3, label='y coordinate (mm)')
            ax3.grid(True, alpha=0.3)

            # Arc length resampling
            ax4 = plt.subplot(3, 4, 4)
            ax4.plot(coords['x_arc'], coords['y_arc'], 'r-', linewidth=1)
            ax4.set_title('Arc Length Resampling')
            ax4.set_xlabel('x (mm)')
            ax4.set_ylabel('y (mm)')
            ax4.grid(True, alpha=0.3)

            # Trend removal
            ax5 = plt.subplot(3, 4, 5)
            detrend = result['detrend']
            ax5.plot(coords['x_arc'], coords['y_arc'], 'b-', label='Original Data', alpha=0.7)
            ax5.plot(coords['x_arc'], detrend['y_trend'], 'r-', label='Trend', linewidth=2)
            ax5.set_title('Trend Removal')
            ax5.set_xlabel('x (mm)')
            ax5.set_ylabel('y (mm)')
            ax5.legend()
            ax5.grid(True, alpha=0.3)

            # Residual analysis
            ax6 = plt.subplot(3, 4, 6)
            ax6.plot(coords['x_arc'], detrend['y_residual'], 'g-', linewidth=1)
            ax6.set_title('Detrended Residual')
            ax6.set_xlabel('x (mm)')
            ax6.set_ylabel('Residual (mm)')
            ax6.grid(True, alpha=0.3)

            # JRC comparison
            ax7 = plt.subplot(3, 4, 7)
            jrc_vals = result['jrc_values']
            methods = ['Uniform X Sampling', 'Uniform Arc Sampling', 'Curvature Weighted']
            jrc_results = [jrc_vals['uniform_x'], jrc_vals['uniform_arc'], jrc_vals['curvature_weighted']]
            bars = ax7.bar(methods, jrc_results, color=['blue', 'red', 'green'])
            ax7.set_title('JRC Calculation Results Comparison')
            ax7.set_ylabel('JRC Values')
            ax7.tick_params(axis='x', rotation=45)
            for bar, value in zip(bars, jrc_results):
                ax7.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                         f'{value:.1f}', ha='center', va='bottom')

            # Curvature distribution
            ax8 = plt.subplot(3, 4, 8)
            curvature = result['curvature']
            if len(curvature) > 0 and len(coords['arc_length'][:len(curvature)]) > 0:
                ax8.plot(coords['arc_length'][:len(curvature)], curvature, 'purple', linewidth=1)
                ax8.set_title('Curvature Distribution')
                ax8.set_xlabel('Arc Length (mm)')
                ax8.set_ylabel('Curvature κ')
                ax8.grid(True, alpha=0.3)

            # Z2 values comparison
            ax9 = plt.subplot(3, 4, 9)
            z2_vals = result['z2_values']
            z2_methods = ['Uniform X Sampling', 'Uniform Arc Sampling', 'Curvature Weighted']
            z2_results = [z2_vals['uniform_x'], z2_vals['uniform_arc'], z2_vals['curvature_weighted']]
            bars_z2 = ax9.bar(z2_methods, z2_results, color=['orange', 'cyan', 'magenta'])
            ax9.set_title('Z2 Values Comparison')
            ax9.set_ylabel('Z2 Values')
            ax9.tick_params(axis='x', rotation=45)
            for bar, value in zip(bars_z2, z2_results):
                ax9.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                         f'{value:.4f}', ha='center', va='bottom')

            # Residual histogram
            ax10 = plt.subplot(3, 4, 10)
            if len(detrend['y_residual']) > 0:
                ax10.hist(detrend['y_residual'], bins=30, alpha=0.7, color='lightblue', edgecolor='black')
                ax10.set_title('Residual Distribution Histogram')
                ax10.set_xlabel('Residual Value (mm)')
                ax10.set_ylabel('Frequency')
                ax10.grid(True, alpha=0.3)

            # Arc length parameterization effect
            ax11 = plt.subplot(3, 4, 11)
            if len(coords['arc_length']) > 0:
                ax11.plot(coords['arc_length'], coords['y_arc'], 'b-', linewidth=1)
                ax11.set_title('Arc Length Parameterization')
                ax11.set_xlabel('Arc Length (mm)')
                ax11.set_ylabel('y Coordinate (mm)')
                ax11.grid(True, alpha=0.3)

            # Bootstrap confidence interval display
            ax12 = plt.subplot(3, 4, 12)
            if jrc_vals['bootstrap_std'] > 0:
                # Plot normal distribution sketch
                x = np.linspace(jrc_vals['bootstrap_mean'] - 3 * jrc_vals['bootstrap_std'],
                                jrc_vals['bootstrap_mean'] + 3 * jrc_vals['bootstrap_std'], 100)
                y = np.exp(-0.5 * ((x - jrc_vals['bootstrap_mean']) / jrc_vals['bootstrap_std']) ** 2)
                ax12.plot(x, y, 'b-', linewidth=2, label='Distribution')
                ax12.axvline(jrc_vals['bootstrap_mean'], color='red', linestyle='--',
                             label=f'Mean={jrc_vals["bootstrap_mean"]:.2f}')
                ax12.axvline(jrc_vals['bootstrap_ci'][0], color='green', linestyle=':',
                             label=f'Lower={jrc_vals["bootstrap_ci"][0]:.2f}')
                ax12.axvline(jrc_vals['bootstrap_ci'][1], color='green', linestyle=':.',
                             label=f'Upper={jrc_vals["bootstrap_ci"][1]:.2f}')
                ax12.set_title('Bootstrap Confidence Interval')
                ax12.set_xlabel('JRC Values')
                ax12.set_ylabel('Probability Density')
                ax12.legend()
                ax12.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save image
            base_name = image_name.replace('.jpg', '')
            output_path = os.path.join(output_dir, f'complex_crack_analysis_{base_name}_enhanced.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"Enhanced visualization results saved: {output_path}")

def create_statistics_charts(all_results, output_dir):
        """Create statistical analysis charts"""

        # Collect data from all valid results
        jrc_uniform_x_values = []
        jrc_uniform_arc_values = []
        jrc_curvature_weighted_values = []
        z2_uniform_x_values = []
        z2_uniform_arc_values = []
        bootstrap_std_values = []
        image_names = []

        for result_info in all_results:
            result = result_info['result']
            if result is not None:
                jrc_vals = result['jrc_values']
                z2_vals = result['z2_values']

                jrc_uniform_x_values.append(jrc_vals['uniform_x'])
                jrc_uniform_arc_values.append(jrc_vals['uniform_arc'])
                jrc_curvature_weighted_values.append(jrc_vals['curvature_weighted'])
                z2_uniform_x_values.append(z2_vals['uniform_x'])
                z2_uniform_arc_values.append(z2_vals['uniform_arc'])
                bootstrap_std_values.append(jrc_vals['bootstrap_std'])
                image_names.append(result_info['image_name'])

        if not jrc_uniform_x_values:
            return

        # Create statistical charts
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # JRC value distribution histogram
        axes[0, 0].hist(jrc_uniform_x_values, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_xlabel('JRC Values')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('JRC Value Distribution (Uniform X Sampling)')
        axes[0, 0].grid(True, alpha=0.3)

        # JRC values comparison box plot for different methods
        jrc_data = [jrc_uniform_x_values, jrc_uniform_arc_values, jrc_curvature_weighted_values]
        axes[0, 1].boxplot(jrc_data, labels=['Uniform X Sampling', 'Uniform Arc Sampling', 'Curvature Weighted'])
        axes[0, 1].set_title('JRC Values Comparison Across Methods')
        axes[0, 1].set_ylabel('JRC Values')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        # Z2 value distribution
        axes[0, 2].hist(z2_uniform_x_values, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[0, 2].set_xlabel('Z2 Values')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].set_title('Z2 Value Distribution (Uniform X Sampling)')
        axes[0, 2].grid(True, alpha=0.3)

        # Bootstrap standard deviation distribution
        axes[1, 0].hist(bootstrap_std_values, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('Bootstrap Standard Deviation')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Uncertainty Distribution')
        axes[1, 0].grid(True, alpha=0.3)

        # JRC values scatter plot comparison
        axes[1, 1].scatter(jrc_uniform_x_values, jrc_uniform_arc_values, alpha=0.6, color='purple')
        min_val = min(min(jrc_uniform_x_values), min(jrc_uniform_arc_values))
        max_val = max(max(jrc_uniform_x_values), max(jrc_uniform_arc_values))
        axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
        axes[1, 1].set_xlabel('Uniform X Sampling JRC')
        axes[1, 1].set_ylabel('Uniform Arc Sampling JRC')
        axes[1, 1].set_title('JRC Values Correlation Between Sampling Methods')
        axes[1, 1].grid(True, alpha=0.3)

        # Sampling method difference analysis
        if len(jrc_uniform_x_values) == len(jrc_uniform_arc_values):
            diff_percent = [(arc - x) / x * 100 for x, arc in zip(jrc_uniform_x_values, jrc_uniform_arc_values) if
                            x != 0]
            axes[1, 2].hist(diff_percent, bins=20, alpha=0.7, color='gold', edgecolor='black')
            axes[1, 2].set_xlabel('Sampling Method Difference (%)')
            axes[1, 2].set_ylabel('Frequency')
            axes[1, 2].set_title('Sampling Method Difference Distribution')
            axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        stats_path = os.path.join(output_dir, 'statistical_analysis_charts.png')
        plt.savefig(stats_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Statistical analysis charts saved: {stats_path}")

        # Create detailed data comparison chart
        fig, ax = plt.subplots(figsize=(15, 8))
        x_pos = np.arange(len(image_names))
        width = 0.25

        ax.bar(x_pos - width, jrc_uniform_x_values, width, label='Uniform X Sampling', alpha=0.8)
        ax.bar(x_pos, jrc_uniform_arc_values, width, label='Uniform Arc Sampling', alpha=0.8)
        ax.bar(x_pos + width, jrc_curvature_weighted_values, width, label='Curvature Weighted', alpha=0.8)

        ax.set_xlabel('Image Number')
        ax.set_ylabel('JRC Values')
        ax.set_title('JRC Values Comparison Across Images')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(image_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        comparison_path = os.path.join(output_dir, 'jrc_values_comparison.png')
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"JRC values comparison chart saved: {comparison_path}")


def create_results_table(all_results):
    """创建结果汇总表"""
    table_data = []

    for result_info in all_results:
        if result_info['result'] is None:
            table_data.append({
                '图像编号': result_info['image_name'],
                '裂隙编号': '-',
                '振幅R(mm)': '-',
                '周期P(mm)': '-',
                '相位β(rad)': '-',
                '中心线位置C(mm)': '-',
                'JRC值': '-'
            })
        else:
            result = result_info['result']
            jrc_vals = result['jrc_values']
            coords = result['coordinates']

            # 计算几何参数
            amplitude_r = np.std(result['detrend']['y_residual']) if len(result['detrend']['y_residual']) > 0 else 0
            period_p = coords['arc_length'][-1] if len(coords['arc_length']) > 0 else 0
            center_c = np.mean(coords['y_arc']) if len(coords['y_arc']) > 0 else 0

            table_data.append({
                '图像编号': result_info['image_name'],
                '裂隙编号': '主裂隙',
                '振幅R(mm)': f"{amplitude_r:.2f}",
                '周期P(mm)': f"{period_p:.2f}",
                '相位β(rad)': '-',
                '中心线位置C(mm)': f"{center_c:.2f}",
                'JRC值': f"{jrc_vals['uniform_x']:.2f}"
            })

    return pd.DataFrame(table_data)

def main():

    # 初始化分析器
    analyzer = ComplexCrackJRCAnalyzer()

    # 创建输出目录
    output_dir = "result3"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")

    # 获取附件3中的所有图像
    attachment3_dir = "img3"

    if not os.path.exists(attachment3_dir):
        print(f"指定路径下不存在： {attachment3_dir}")
        return

    # 获取所有JPG文件
    image_files = []
    for file in os.listdir(attachment3_dir):
        if file.lower().endswith('.jpg'):
            image_files.append(file)

    image_files.sort()
    print(f"找到 {len(image_files)} 个图像文件")

    # 分析所有图像
    all_results = []
    for img_file in image_files:
        input_path = os.path.join(attachment3_dir, img_file)
        print(f"\n分析图像: {img_file}")

        try:
            image = cv_imread(input_path)
            if image is None:
                print(f"  无法读取图像")
                all_results.append({'image_name': img_file, 'result': None})
                continue

            # 分析复杂裂隙
            result = analyzer.analyze_crack_from_image(image)

            if result is not None:
                jrc_vals = result['jrc_values']
                z2_vals = result['z2_values']

                print(f"  Z2值: 等x={z2_vals['uniform_x']:.4f}, "
                      f"等弧长={z2_vals['uniform_arc']:.4f}, "
                      f"曲率加权={z2_vals['curvature_weighted']:.4f}")

                print(f"  JRC值: 等x={jrc_vals['uniform_x']:.2f}, "
                      f"等弧长={jrc_vals['uniform_arc']:.2f}, "
                      f"曲率加权={jrc_vals['curvature_weighted']:.2f}")

                print(f"  Bootstrap: 均值={jrc_vals['bootstrap_mean']:.2f}, "
                      f"标准差={jrc_vals['bootstrap_std']:.2f}")

                # 可视化结果
                analyzer.visualize_analysis(result, img_file, output_dir)
            else:
                print(f"  未检测到有效的复杂裂隙")

            all_results.append({'image_name': img_file, 'result': result})

        except Exception as e:
            print(f"  处理失败: {e}")
            all_results.append({'image_name': img_file, 'result': None})

    # 创建结果汇总表
    results_table = create_results_table(all_results)

    # 保存表格
    table_path = os.path.join(output_dir, "复杂裂隙JRC分析结果汇总.csv")
    results_table.to_csv(table_path, index=False, encoding='utf-8-sig')
    print(f"\n结果汇总表已保存: {table_path}")

    # 打印表格
    print("\n表2 复杂裂隙的定量分析建模结果汇总")
    print("="*90)
    print("图像编号      | 裂隙编号  | 振幅R(mm)  | 周期P(mm)  | 相位β(rad) | 中心线位置C(mm) | JRC值")
    print("-"*90)
    for _, row in results_table.iterrows():
        print(f"{row['图像编号']:12} | {row['裂隙编号']:8} | {row['振幅R(mm)']:10} | "
              f"{row['周期P(mm)']:10} | {row['相位β(rad)']:10} | "
              f"{row['中心线位置C(mm)']:14} | {row['JRC值']:6}")

    # 重点图像分析统计
    key_images = ["图3-1.jpg", "图3-2.jpg", "图3-3.jpg"]
    print(f"\n重点图像分析统计:")

    for key_img in key_images:
        key_result = None
        for result_info in all_results:
            if result_info['image_name'] == key_img:
                key_result = result_info['result']
                break

        print(f"\n{key_img}:")
        if key_result is not None:
            jrc_vals = key_result['jrc_values']
            z2_vals = key_result['z2_values']

            print(f"  采样方法比较:")
            print(f"    等x采样:    Z2={z2_vals['uniform_x']:.4f}, JRC={jrc_vals['uniform_x']:.2f}")
            print(f"    等弧长采样: Z2={z2_vals['uniform_arc']:.4f}, JRC={jrc_vals['uniform_arc']:.2f}")
            print(f"    曲率加权:   Z2={z2_vals['curvature_weighted']:.4f}, JRC={jrc_vals['curvature_weighted']:.2f}")

            # Q3-14: 方法对比定量指标
            if jrc_vals['uniform_x'] > 0:
                delta_samp = (jrc_vals['uniform_arc'] - jrc_vals['uniform_x']) / jrc_vals['uniform_x'] * 100
                print(f"  采样方法差异: Δsamp = {delta_samp:.1f}%")

            print(f"  不确定度分析:")
            print(f"    Bootstrap均值: {jrc_vals['bootstrap_mean']:.2f}")
            print(f"    标准误差: {jrc_vals['bootstrap_std']:.2f}")
            print(f"    95%置信区间: [{jrc_vals['bootstrap_ci'][0]:.2f}, {jrc_vals['bootstrap_ci'][1]:.2f}]")
        else:
            print("  未检测到有效的复杂裂隙特征")
        analyzer.visualize_analysis(key_result, key_img, output_dir)
        create_statistics_charts(all_results, output_dir)


if __name__ == "__main__":
    main()