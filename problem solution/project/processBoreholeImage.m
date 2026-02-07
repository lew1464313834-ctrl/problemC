function processBoreholeImage()
    % 主函数：处理地质钻孔图像（仅显示原图与多尺度校正结果）
    % ====== 可改的输入路径 ======
    imagePath = '1-10.jpg';

    % 读取图像
    img = imread(imagePath);

    % 转换为灰度图像
    if size(img, 3) == 3
        img_gray = rgb2gray(img);
    else
        img_gray = img;
    end

    % 转换为双精度用于处理（[0,1]）
    img_double = im2double(img_gray);

    % ---- 处理流程（无中间显示） ----
    % 1) 光照不均校正
    img_corrected = correct_illumination(img_double);

    % 2) 去除条纹干扰（频域抑制垂直条纹）
    img_filtered = remove_stripes(img_corrected);

    % 3) 几何校正（估计主方向并旋转）
    img_geometric = geometric_correction(img_filtered);

    % 4) 多尺度干扰抑制（NLM + 形态学修复）
    img_denoised = multi_scale_denoising(img_geometric);

    % 背景更淡 + 裂缝加深
    img_final = lighten_background(img_denoised, ...
        'Amount',        0.18, ...
        'Gamma',         0.9, ...
        'ProtectEdges',  true, ...
        'EdgeSigma',     1.0, ...
        'DeepenCracks',  true, ...
        'CrackStrength', 0.28, ...
        'CrackLengths',  [9 15 21], ...
        'CrackAngles',   0:15:165, ...
        'CrackSigma',    1.0);

    % ==== 保存最终结果到原目录，且尺寸与原图一致 ====
    % 若中途有几何裁剪或数值误差，强制缩放到与原灰度图同尺寸
    if ~isequal(size(img_final), size(img_gray))
        img_final = imresize(img_final, size(img_gray), 'bilinear');
    end
    [folder, base, ext] = fileparts(imagePath);
    if isempty(folder), folder = pwd; end
    % 和原图同目录，文件名附加 _result，格式沿用原图扩展名
    outPath = fullfile(folder, [base '_result' ext]);
    % 保存（确保在 [0,1]）
    img_to_save = min(max(img_final, 0), 1);
    imwrite(img_to_save, outPath);
    fprintf('已保存处理结果：%s\n', outPath);

    % ---- 仅输出原图与最终结果 ----
    figure('Name', '原图与预处理结果', 'Position', [100, 100, 500, 1200]);
    subplot(1, 2, 1);
    imshow(img_double);
    title('原始图像');

    subplot(1, 2, 2);
    imshow(img_final);
    title('结果');
end

function img_corrected = correct_illumination(img)
    % 使用顶帽变换校正光照不均
    se = strel('disk', 50); % 大结构元素用于估计背景
    background = imopen(img, se);
    img_corrected = img - background;
    img_corrected = imadjust(img_corrected); % 增强对比度
end

function img_filtered = remove_stripes(img)
    % 使用频域滤波去除纵向条纹

    % 傅里叶变换
    F = fft2(img);
    F_shifted = fftshift(F);

    % 创建频域滤波器 - 抑制垂直方向的频率分量
    [M, N] = size(img);
    filter = ones(M, N);
    center_x = N/2 + 1;

    % 抑制垂直条纹（水平频率）
    stripe_width = 5; % 滤波器宽度
    for x = 1:N
        if abs(x - center_x) < stripe_width
            filter(:, x) = 0.2; % 强烈抑制中心垂直线
        elseif abs(x - center_x) < 20
            filter(:, x) = 0.7; % 部分抑制附近的垂直线
        end
    end

    % 应用滤波器并逆变换
    F_filtered = F_shifted .* filter;
    img_filtered = real(ifft2(ifftshift(F_filtered)));

    % 归一化到 [0,1]
    img_filtered = mat2gray(img_filtered);
end

function img_geometric = geometric_correction(img)
    % 简单的几何校正示例：根据梯度方向估计整体倾角并旋转
    [Gx, Gy] = imgradientxy(img);
    orientation = atan2(Gy, Gx);
    mean_orientation = mean(orientation(:), 'omitnan'); % 避免 NaN 干扰
    img_geometric = imrotate(img, -rad2deg(mean_orientation), 'bilinear', 'crop');
end

function img_denoised = multi_scale_denoising(img)
    % 多尺度干扰抑制：NLM 小尺度平滑 + 形态学/区域修复中尺度处理

    % 小尺度：非局部均值（需要本地 imnlmfilt.m）
    img_small_denoise = imnlmfilt(img, 'DegreeOfSmoothing', 0.05);

    % 中尺度：检测水平/垂直结构并修复
    se_h = strel('rectangle', [3, 30]);   % 水平拼接线
    se_v = strel('rectangle', [30, 3]);   % 垂直钻进痕迹
    horizontal_lines = imtophat(img, se_h);
    vertical_lines   = imtophat(img, se_v);

    medium_scale_noise = horizontal_lines + vertical_lines;
    medium_scale_noise = medium_scale_noise > 0.1;

    img_medium_denoise = img;
    img_medium_denoise(medium_scale_noise) = 0;
    img_medium_denoise = regionfill(img_medium_denoise, medium_scale_noise);

    % 融合（偏保边）
    img_denoised = 0.7 * img_small_denoise + 0.3 * img_medium_denoise;
end

% 背景更淡 + 裂缝加深
function out = lighten_background(img, varargin)
% 将背景（岩层）颜色适度变淡，同时对裂缝（暗线状结构）进行加深
% 参数：
%   'Amount'        : 向白色混合强度（0~1），默认 0.18，越大背景越淡
%   'Gamma'         : 伽马（<1 提亮，>1 变暗），默认 0.9
%   'ProtectEdges'  : 是否保护边缘/细节（默认 true）
%   'EdgeSigma'     : 边缘掩膜的高斯平滑 sigma（默认 1.0）
%   'DeepenCracks'  : 是否加深裂缝（默认 false）
%   'CrackStrength' : 裂缝加深强度（0~1，默认 0.28）
%   'CrackLengths'  : 黑帽检测的线元长度数组，默认 [9 15 21]
%   'CrackAngles'   : 检测方向（度），默认 0:15:165
%   'CrackSigma'    : 裂缝响应图平滑 sigma（默认 1.0）

    p = inputParser;
    p.addParameter('Amount', 0.18, @(x) isnumeric(x) && isscalar(x) && x>=0 && x<=1);
    p.addParameter('Gamma', 0.9,    @(x) isnumeric(x) && isscalar(x) && x>0);
    p.addParameter('ProtectEdges', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('EdgeSigma', 1.0, @(x) isnumeric(x) && isscalar(x) && x>=0);

    p.addParameter('DeepenCracks', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('CrackStrength', 0.28, @(x) isnumeric(x) && isscalar(x) && x>=0 && x<=1);
    p.addParameter('CrackLengths',  [9 15 21], @(x) isnumeric(x) && isvector(x));
    p.addParameter('CrackAngles',   0:15:165,  @(x) isnumeric(x) && isvector(x));
    p.addParameter('CrackSigma',    1.0, @(x) isnumeric(x) && isscalar(x) && x>=0);

    p.parse(varargin{:});
    A   = p.Results.Amount;
    Gm  = p.Results.Gamma;
    es  = p.Results.EdgeSigma;1200
    protect = logical(p.Results.ProtectEdges);

    deepenCrack  = logical(p.Results.DeepenCracks);
    kCrack       = p.Results.CrackStrength;
    crackLens    = p.Results.CrackLengths;
    crackAngles  = p.Results.CrackAngles;
    crackSigma   = p.Results.CrackSigma;

    img = im2double(img);

    % 背景掩膜：梯度越小越像背景
    if protect
        [Gmag, ~] = imgradient(img);
        bgMask = 1 - mat2gray(Gmag);   % 背景高，边缘低
        if es > 0, bgMask = imgaussfilt(bgMask, es); end
        L = A * bgMask;                % 背景处更“淡”
    else
        L = A;                         % 全局均匀变淡
    end

    % 背景变淡（向白色混合）1200
    out = img .* (1 - L) + L;

    % 裂缝加深：多方向多尺度黑帽
    if deepenCrack
        C = crack_map_blackhat(img, crackLens, crackAngles);  % 裂缝响应
        if crackSigma > 0
            C = imgaussfilt(C, crackSigma);
        end
        C = mat2gray(C);
        out = out .* (1 - kCrack * C);
    end

    % 轻度伽马提亮
    out = imadjust(out, [], [], Gm);
    out = min(max(out, 0), 1);
end

% 裂缝响应：多方向多尺度黑帽
function C = crack_map_blackhat(I, lengths, angles)
    I = im2double(I);
    C = zeros(size(I));
    for L = lengths
        for ang = angles
            se = strel('line', L, ang);
            resp = imbothat(I, se);   % 强调暗线（裂缝）
            C = max(C, resp);
        end
    end
end
