function J = imnlmfilt(I, varargin)
%IMNLMFILT  简化实现的非局部均值（Non-Local Means）滤波（灰度 2D）
%
%   J = imnlmfilt(I) 
%   J = imnlmfilt(I,'DegreeOfSmoothing',0.05, ...
%                    'SearchWindowSize',21, ...
%                    'ComparisonWindowSize',7, ...
%                    'Padding','symmetric')
%
% 支持的 Name-Value：
%   'DegreeOfSmoothing'     : [0,+inf) 的无量纲系数（默认 0.05）。越大越平滑。
%   'SearchWindowSize'      : 搜索窗大小（奇数，默认 21）。
%   'ComparisonWindowSize'  : 补丁（patch）大小（奇数，默认 7）。
%   'H'                     : 直接指定滤波强度 h（可替代 DegreeOfSmoothing）。
%   'Padding'               : 边界填充方式（'symmetric'|'replicate'，默认'symmetric'）。
%
% 说明：
% - 若提供 'H'，优先使用 H；否则 h = sqrt( var(I(:)) * max(1e-12, DegreeOfSmoothing) )。
% - 仅实现 2D 灰度，若输入为 RGB 将转换为灰度。
% - 输入 I 建议为 double/single 在 [0,1]，否则内部会缩放到 [0,1] 后再处理并还原。

% ---------- 参数与输入检查 ----------
p = inputParser;
p.addParameter('DegreeOfSmoothing', 0.05, @(x) isnumeric(x) && isscalar(x) && x>=0);
p.addParameter('SearchWindowSize', 21, @(x) isnumeric(x) && isscalar(x) && mod(x,2)==1 && x>=3);
p.addParameter('ComparisonWindowSize', 7, @(x) isnumeric(x) && isscalar(x) && mod(x,2)==1 && x>=3);
p.addParameter('Padding', 'symmetric', @(s) ischar(s) || isstring(s));
p.addParameter('H', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x>0));
p.parse(varargin{:});
opts = p.Results;

% 转灰度
if ndims(I)==3
    I = rgb2gray(I);
end

origClass = class(I);
I = single(I);  % 用单精度更快
% 归一化到 [0,1]，保留还原因子
Imin = min(I(:)); Imax = max(I(:));
scale = max(Imax - Imin, eps('single'));
In = (I - Imin) / scale;

% 滤波强度 h
if isempty(opts.H)
    v = var(double(In(:)));
    h = sqrt(max(v, 1e-12) * max(opts.DegreeOfSmoothing, 1e-12));
else
    % 若用户直接给了 H，则认为 H 已按当前强度尺度
    h = single(opts.H);
end
h2 = h^2;

sw = opts.SearchWindowSize;
pw = opts.ComparisonWindowSize;
rS = (sw-1)/2;
rP = (pw-1)/2;

% 预计算补丁高斯核
G = gaussianKernel2D(pw, pw, pw/6); % sigma ~ 窗口/6，较常用
G = double(G);

% 边界填充
padSize = rS + rP;  % 足够覆盖搜索位移 + 补丁半径
InPad = padarray(In, [padSize padSize], opts.Padding, 'both');

% 预分配
[mPad,nPad] = size(InPad);
num = zeros(mPad, nPad, 'single'); % 加权和
den = zeros(mPad, nPad, 'single'); % 权重和

% 为补丁 SSD 使用的滤波器（与 G 相同）
patchFilter = double(G);

% 主循环：对搜索窗内的位移逐一累积
for dy = -rS:rS
    for dx = -rS:rS
        if dy==0 && dx==0
            % 自身也参与（NLM 常见做法），可增强数值稳定性
            Sh = InPad;
        else
            Sh = circshift(InPad, [dy dx]); % 我们在充足 padding 上做 circshift，不会污染中间有效区域
        end

        % 计算该位移对应的补丁距离（逐像素的 SSD 再用补丁核求和）
        diff2 = (InPad - Sh).^2;
        ssd = imfilter(diff2, patchFilter, 'conv', opts.Padding, 'same');

        % 权重（经典 NLM）
        w = exp(-ssd / max(h2, 1e-12));

        % 累积
        num = num + w .* Sh;
        den = den + w;
    end
end

% 归一化，裁剪为原始大小
Jpad = num ./ max(den, eps('single'));
J = Jpad(1+padSize:end-padSize, 1+padSize:end-padSize);

% 反归一化并转换回原类型
J = J * scale + Imin;
J = cast(J, origClass);
end

% --------- 辅助函数：二维高斯核 ---------
function K = gaussianKernel2D(h, w, sigma)
if nargin<3 || isempty(sigma)
    sigma = 0.25*min(h,w);
end
yc = (-(h-1)/2:(h-1)/2);
xc = (-(w-1)/2:(w-1)/2);
[X, Y] = meshgrid(xc, yc);
K = exp(-(X.^2 + Y.^2) / (2*sigma*sigma));
K = K / sum(K(:));
end
