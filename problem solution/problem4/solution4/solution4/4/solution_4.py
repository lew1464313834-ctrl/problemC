
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



@dataclass
class Borehole:
    """钻孔几何与深度"""
    id: str
    x_mm: float
    y_mm: float
    depth_m: int  # 深度分层数（整数米）
#超参数设置
@dataclass
class Priors:

    alpha_same: float = 3.0          # 同层两孔都有裂缝的得分
    alpha_partial: float = -0.5      # 仅一孔有裂缝的得分（负值惩罚）
    beta_near_layer: float = 1.2     # 邻层（z±1）共现奖励
    prior_unknown: float = 0.30      # 未知层（None）先验观测概率
    dir_pref_h: float = 0.0          # 水平边方向先验偏置
    dir_pref_v: float = 0.0          # 垂直边方向先验偏置
    lambda_depth: float = 0.9        # 层间 Potts/Ising 耦合（同边上下层）
    lambda_cross: float = 0.6        # 层内邻边耦合（共享节点的边）
    w_dist: float = 0.0              # 距离惩罚权重（本题相邻边=1m，可设0）
    corr_len_m: float = 1.0          # 距离相关长度（米）
    w_jrc: float = 0.0               # JRC 影响的权重（0=关闭）
    jrc_mode: str = "off"            # "reduce"|"increase"|"off"
    iters: int = 15                  # Mean-Field 迭代次数
    seed: int = 0

# ========== 工具函数 ==========

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def presence_prob(x: Optional[int], p0: float) -> float:
    """将 {1,0,None} 转为概率"""
    if x is None:
        return float(p0)
    return float(x)

def neighbor_layers_evidence(Xi: List[Optional[int]], Xj: List[Optional[int]],
                             z: int, p0: float) -> float:
    """邻层协同证据：上下各看一层（均转为概率），返回 [0,2] 的实数和"""
    acc = 0.0
    for dz in (-1, +1):
        k = z + dz
        if 0 <= k < len(Xi) and 0 <= k < len(Xj):
            pi = presence_prob(Xi[k], p0)
            pj = presence_prob(Xj[k], p0)
            acc += pi * pj
    return acc


def build_edges(bhs: List[Borehole]) -> List[Tuple[int,int,float,str]]:

    edges: List[Tuple[int,int,float,str]] = []
    for i in range(len(bhs)):
        for j in range(i+1, len(bhs)):
            dx = abs(bhs[i].x_mm - bhs[j].x_mm)
            dy = abs(bhs[i].y_mm - bhs[j].y_mm)
            if (dx == 1000 and dy == 0):
                edges.append((i, j, 1.0, "H"))
            elif (dx == 0 and dy == 1000):
                edges.append((i, j, 1.0, "V"))
    return edges

def neighbor_edge_indices(edges: List[Tuple[int,int,float,str]]) -> Dict[int, List[int]]:
    # 建立端点到边的映射
    node2edges: Dict[int, List[int]] = {}
    for ei, (u,v,_,_) in enumerate(edges):
        node2edges.setdefault(u, []).append(ei)
        node2edges.setdefault(v, []).append(ei)
    # 汇总邻边
    nbrs: Dict[int, List[int]] = {}
    for ei, (u,v,_,_) in enumerate(edges):
        nb = set(node2edges[u] + node2edges[v])
        nb.discard(ei)
        nbrs[ei] = sorted(nb)
    return nbrs

# ========== 数据项打分 θ_{e,z} ==========

def data_score_for_edge_layer(bhs: List[Borehole],
                              edges: List[Tuple[int,int,float,str]],
                              presence: Dict[str, List[Optional[int]]],
                              jrc: Optional[Dict[str, List[Optional[float]]]],
                              pri: Priors,
                              z: int,
                              eidx: int) -> float:

    u, v, dist_m, orient = edges[eidx]
    bu, bv = bhs[u], bhs[v]
    Xu = presence.get(bu.id, [])
    Xv = presence.get(bv.id, [])
    # 超层补齐
    Xu = (Xu + [None]*z)[:max(z+1, len(Xu))]
    Xv = (Xv + [None]*z)[:max(z+1, len(Xv))]

    # 同层证据（转为概率以处理 None）
    pu = presence_prob(Xu[z] if z < len(Xu) else None, pri.prior_unknown)
    pv = presence_prob(Xv[z] if z < len(Xv) else None, pri.prior_unknown)
    same = pu * pv
    # 单侧（仅一孔）证据
    partial = pu * (1.0 - pv) + (1.0 - pu) * pv
    # 邻层协同
    near = neighbor_layers_evidence(Xu, Xv, z, pri.prior_unknown)

    # 方向偏置
    dir_bias = pri.dir_pref_h if orient == "H" else pri.dir_pref_v
    # 距离惩罚
    dist_penalty = - pri.w_dist * (dist_m / max(pri.corr_len_m, 1e-9))

    
    jrc_term = 0.0
    if pri.w_jrc != 0.0 and jrc is not None:
        Ju = jrc.get(bu.id, [None]*(z+1))[z] if z < len(jrc.get(bu.id, [])) else None
        Jv = jrc.get(bv.id, [None]*(z+1))[z] if z < len(jrc.get(bv.id, [])) else None
        if Ju is not None and Jv is not None:
            Javg = 0.5*(float(Ju)+float(Jv))
            # 规约到 [0,1]（假设 0~20）
            Jr = max(0.0, min(1.0, Javg/20.0))
            if pri.jrc_mode == "reduce":
                jrc_term = - pri.w_jrc * Jr          # 粗糙大 → 传导难
            elif pri.jrc_mode == "increase":
                jrc_term = + pri.w_jrc * Jr          # 粗糙大 → 传导易（如裂隙更发育）
            else:
                jrc_term = 0.0

    theta = (pri.alpha_same * same
             + pri.alpha_partial * partial
             + pri.beta_near_layer * near
             + dir_bias + dist_penalty + jrc_term)
    return float(theta)

# ========== Mean-Field 近似推断 ==========

def mean_field_infer(bhs: List[Borehole],
                     presence: Dict[str, List[Optional[int]]],
                     pri: Priors,
                     jrc: Optional[Dict[str, List[Optional[float]]]] = None,
                     out_debug: bool = False) -> Tuple[List[Tuple[int,int,float,str]],
                                                       Dict[int, np.ndarray],
                                                       Dict[int, List[int]]]:
    np.random.seed(pri.seed)
    edges = build_edges(bhs)
    nbrs = neighbor_edge_indices(edges)
    Z = max(b.depth_m for b in bhs)          # 层数
    E = len(edges)                            # 边数

    # 预先计算每层每边的数据打分 θ
    thetas = np.zeros((Z, E), dtype=np.float64)
    for z in range(Z):
        for eidx in range(E):
            thetas[z, eidx] = data_score_for_edge_layer(bhs, edges, presence, jrc, pri, z, eidx)

    # 初始化：由 θ 的 sigmoid 得初值
    q = sigmoid(thetas.copy())

    # Mean-Field 迭代：q^{t+1} = sigmoid( θ + λd·上下层 + λc·邻边和 )
    for _ in range(pri.iters):
        q_new = thetas.copy()
        for z in range(Z):
            # 层间耦合（同一边 z±1）
            if pri.lambda_depth != 0.0:
                up = q[z-1,:] if z-1 >= 0 else 0.0
                dn = q[z+1,:] if z+1 < Z else 0.0
                q_new[z,:] += pri.lambda_depth * (up + dn)
            # 层内邻边耦合
            if pri.lambda_cross != 0.0:
                acc = np.zeros(E, dtype=np.float64)
                for eidx in range(E):
                    if nbrs[eidx]:
                        acc[eidx] = np.sum(q[z, nbrs[eidx]])
                q_new[z,:] += pri.lambda_cross * acc
        q = sigmoid(q_new)

    q_layers = {z: q[z,:].copy() for z in range(Z)}
    if out_debug:
        print("theta range:", thetas.min(), thetas.max(), "q range:", q.min(), q.max())
    return edges, q_layers, nbrs

# ========== 可视化（全部英文标签） ==========

def plot_layer(bhs: List[Borehole], edges, qz: np.ndarray, z: int, out_path: str) -> None:
    """单层边概率可视化（线宽/透明度由 q 决定；英文标签）"""
    id2pos = {b.id: (b.x_mm/1000.0, b.y_mm/1000.0) for b in bhs}
    plt.figure(figsize=(4.8,3.8))
    # nodes
    for b in bhs:
        x,y = id2pos[b.id]
        plt.plot([x],[y],'o', color='k')
        plt.text(x+0.03, y+0.03, b.id, fontsize=9)
    # edges
    for eidx,(u,v,_,_) in enumerate(edges):
        x1,y1 = id2pos[bhs[u].id]; x2,y2 = id2pos[bhs[v].id]
        p = float(qz[eidx])
        lw = 0.5 + 4.0*p
        plt.plot([x1,x2],[y1,y2], '-', alpha=0.15+0.8*p, linewidth=lw)
        mx,my = (x1+x2)/2,(y1+y2)/2
        plt.text(mx, my, f"{p:.2f}", fontsize=8)
    plt.title(f"Connectivity probability, layer {z}-{z+1} m")
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.axis('equal'); plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()

def plot_wire3d(bhs: List[Borehole], edges, q_layers: Dict[int,np.ndarray],
                thr: float, out_path: str) -> None:
    # """3D 线框：仅画 q>=thr 的边（英文标签）"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    id2pos = {b.id: (b.x_mm/1000.0, b.y_mm/1000.0) for b in bhs}
    fig = plt.figure(figsize=(5.2,4.2))
    ax = fig.add_subplot(111, projection='3d')
    # borehole polylines
    for b in bhs:
        x,y = id2pos[b.id]
        ax.plot([x,x],[y,y],[0,b.depth_m], '--', linewidth=1.0, alpha=0.6, color='gray')
        ax.text(x, y, b.depth_m+0.1, b.id, fontsize=9)
    # edges
    for z,qz in q_layers.items():
        for eidx,(u,v,_,_) in enumerate(edges):
            p = float(qz[eidx])
            if p >= thr:
                x1,y1 = id2pos[bhs[u].id]; x2,y2 = id2pos[bhs[v].id]
                ax.plot([x1,x2],[y1,y2],[z+0.5,z+0.5], '-', linewidth=1.0+3.0*p, alpha=0.3+0.6*p)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("depth (m)")
    ax.set_title(f"Edges with probability ≥ {thr:.2f}")
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

# ========== 不确定度与补孔建议（英文文件） ==========

def uncertainty_and_infill(bhs: List[Borehole], edges, q_layers: Dict[int,np.ndarray],
                           topk: int = 3) -> List[Tuple[float,float,float]]:
    """按 u=p(1-p) 对每层边中点累计，返回 top-k 的 (x,y,score)"""
    id2pos = {b.id: (b.x_mm/1000.0, b.y_mm/1000.0) for b in bhs}
    heat: Dict[Tuple[float,float], float] = {}
    for z, qz in q_layers.items():
        for eidx,(u,v,_,_) in enumerate(edges):
            p = float(qz[eidx]); uct = p*(1.0-p)
            x1,y1 = id2pos[bhs[u].id]; x2,y2 = id2pos[bhs[v].id]
            mx,my = (x1+x2)/2,(y1+y2)/2
            heat[(mx,my)] = heat.get((mx,my), 0.0) + uct
    tops = sorted(heat.items(), key=lambda kv: kv[1], reverse=True)[:topk]
    return [(x,y,score) for (x,y),score in tops]


def plot_heatmap(bhs: List[Borehole], edges, q_layers: Dict[int, np.ndarray],
                 out_path: str) -> None:
    # """生成整体连通性热力图"""
    id2pos = {b.id: (b.x_mm / 1000.0, b.y_mm / 1000.0) for b in bhs}

    # 计算所有层的平均连通概率
    all_probs = np.array(list(q_layers.values()))
    mean_probs = np.mean(all_probs, axis=0)

    plt.figure(figsize=(10, 8))

    # 绘制钻孔位置
    for b in bhs:
        x, y = id2pos[b.id]
        plt.plot(x, y, 'o', markersize=10, color='black')
        plt.text(x + 0.05, y + 0.05, b.id, fontsize=10, fontweight='bold')

    # 绘制边，颜色和宽度表示连通概率
    for eidx, (u, v, _, _) in enumerate(edges):
        x1, y1 = id2pos[bhs[u].id]
        x2, y2 = id2pos[bhs[v].id]
        prob = mean_probs[eidx]

        # 使用颜色映射表示概率
        color = plt.cm.RdYlGn(prob)  # 红-黄-绿颜色映射
        plt.plot([x1, x2], [y1, y2], '-', color=color,
                 linewidth=2 + 8 * prob, alpha=0.7)

        # 在边中点标注概率值
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        plt.text(mx, my, f'{prob:.2f}', fontsize=8,
                 ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('Overall Connectivity Heatmap (Mean Probability Across All Layers)')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.3)

    # 添加颜色条
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label('Connectivity Probability')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_uncertainty(bhs: List[Borehole], edges, q_layers: Dict[int, np.ndarray],
                     out_path: str) -> None:
    """可视化每条边的不确定性 (p*(1-p))"""
    id2pos = {b.id: (b.x_mm / 1000.0, b.y_mm / 1000.0) for b in bhs}

    # 计算不确定性
    uncertainties = {}
    for z, qz in q_layers.items():
        for eidx, (u, v, _, _) in enumerate(edges):
            p = float(qz[eidx])
            uncertainty = p * (1 - p)
            edge_key = (bhs[u].id, bhs[v].id)
            if edge_key not in uncertainties:
                uncertainties[edge_key] = []
            uncertainties[edge_key].append(uncertainty)

    # 计算平均不确定性
    avg_uncertainties = {}
    for edge_key, uncert_list in uncertainties.items():
        avg_uncertainties[edge_key] = np.mean(uncert_list)

    plt.figure(figsize=(10, 8))

    # 绘制钻孔位置
    for b in bhs:
        x, y = id2pos[b.id]
        plt.plot(x, y, 'o', markersize=10, color='black')
        plt.text(x + 0.05, y + 0.05, b.id, fontsize=10, fontweight='bold')

    # 绘制边，颜色和宽度表示不确定性
    for eidx, (u, v, _, _) in enumerate(edges):
        x1, y1 = id2pos[bhs[u].id]
        x2, y2 = id2pos[bhs[v].id]
        edge_key = (bhs[u].id, bhs[v].id)
        uncertainty = avg_uncertainties[edge_key]

        # 使用颜色映射表示不确定性（高不确定性用红色）
        color = plt.cm.Reds(uncertainty)
        plt.plot([x1, x2], [y1, y2], '-', color=color,
                 linewidth=2 + 8 * uncertainty, alpha=0.7)

        # 在边中点标注不确定性值
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        plt.text(mx, my, f'{uncertainty:.2f}', fontsize=8,
                 ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('Uncertainty Visualization (Higher Values = More Uncertain)')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.3)

    # 添加颜色条
    sm = plt.cm.ScalarMappable(cmap=plt.cm.Reds, norm=plt.Normalize(vmin=0, vmax=0.25))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label('Uncertainty (p*(1-p))')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_connectivity_trend(bhs: List[Borehole], edges, q_layers: Dict[int, np.ndarray],
                            out_path: str) -> None:
    # """绘制各边在不同层的连通性变化趋势"""
    id2pos = {b.id: (b.x_mm / 1000.0, b.y_mm / 1000.0) for b in bhs}

    plt.figure(figsize=(12, 8))

    # 为每条边绘制连通性随深度的变化
    for eidx, (u, v, _, _) in enumerate(edges):
        x1, y1 = id2pos[bhs[u].id]
        x2, y2 = id2pos[bhs[v].id]
        edge_label = f"{bhs[u].id}-{bhs[v].id}"

        # 获取该边在各层的概率
        depths = list(q_layers.keys())
        probs = [float(q_layers[z][eidx]) for z in depths]

        # 使用不同颜色和线型绘制每条边的趋势
        color = plt.cm.Set1(eidx % 10)
        plt.plot(depths, probs, marker='o', linewidth=2, markersize=6,
                 label=edge_label, color=color)

    plt.xlabel('Layer Depth (m)')
    plt.ylabel('Connectivity Probability')
    plt.title('Connectivity Probability Trends Across Layers')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.xticks(list(q_layers.keys()))

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_3d_uncertainty(bhs: List[Borehole], edges, q_layers: Dict[int, np.ndarray],
                        out_path: str) -> None:
    # """3D可视化不确定性"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    id2pos = {b.id: (b.x_mm / 1000.0, b.y_mm / 1000.0) for b in bhs}

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制钻孔轨迹
    for b in bhs:
        x, y = id2pos[b.id]
        ax.plot([x, x], [y, y], [0, b.depth_m], '--', linewidth=1.0,
                alpha=0.6, color='gray')
        ax.text(x, y, b.depth_m + 0.1, b.id, fontsize=9)

    # 计算并绘制不确定性
    for z, qz in q_layers.items():
        for eidx, (u, v, _, _) in enumerate(edges):
            p = float(qz[eidx])
            uncertainty = p * (1 - p)

            if uncertainty > 0.1:  # 只显示较高不确定性的边
                x1, y1 = id2pos[bhs[u].id]
                x2, y2 = id2pos[bhs[v].id]

                # 使用颜色表示不确定性
                color = plt.cm.Reds(uncertainty * 2)  # 放大颜色映射范围
                ax.plot([x1, x2], [y1, y2], [z + 0.5, z + 0.5], '-',
                        linewidth=1.0 + 5.0 * uncertainty,
                        alpha=0.3 + 0.7 * uncertainty, color=color)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("depth (m)")
    ax.set_title("3D Uncertainty Visualization (High Uncertainty Edges)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close()


# ========== 演示入口（把 presence 换成你的勾选表即可） ==========

if __name__ == "__main__":
    bhs = [
        Borehole("1", 500, 2000, 7),
        Borehole("2", 1500, 2000, 7),
        Borehole("3", 2500, 2000, 7),
        Borehole("4", 500, 1000, 5),  # 孔4较浅
        Borehole("5", 1500, 1000, 7),
        Borehole("6", 2500, 1000, 7),
    ]

    # 2) presence：你统计的“每米层是否有裂缝”的勾选（1/0/None），长度=7
    presence: Dict[str, List[Optional[int]]] = {
        "1": [1, 0, 0, 0, 0, 0, 0],
        "2": [1, 1, 1, 1, 1, 1, 1],
        "3": [0, 1, 1, 1, 1, 1, 1],
        "4": [1, 1, 1, 1, 1, None, None],  # 5–7 m
        "5": [1, 0, 0, 0, 0, 0, 0],
        "6": [0, 1, 0, 0, 0, 0, 0],
    }

    pri = Priors(
        alpha_same=3.0,  # 证据强时仍给足
        alpha_partial=-1.5,  # 单侧证据强惩罚
        beta_near_layer=0.6,  # 邻层协同降一半
        prior_unknown=0.10,  # 未知层更保守
        dir_pref_h=0.0, dir_pref_v=0.0,
        lambda_depth=0.3,  # 层间耦合弱化
        lambda_cross=0.2,  # 层内耦合弱化
        w_dist=0.0, corr_len_m=1.0,
        w_jrc=0.0, jrc_mode="off",
        iters=15, seed=42
    )
    # 在现有可视化代码后添加新的可视化功能
    print("Generating additional visualizations...")
    edges, q_layers, nbrs = mean_field_infer(bhs, presence, pri, out_debug=True)

    # 生成热力图
    plot_heatmap(bhs, edges, q_layers, "./q4_mrf_out/heatmap.png")

    # 生成不确定性可视化
    plot_uncertainty(bhs, edges, q_layers, "./q4_mrf_out/uncertainty.png")

    # 生成连通性趋势图
    plot_connectivity_trend(bhs, edges, q_layers, "./q4_mrf_out/connectivity_trend.png")

    # 生成3D不确定性可视化
    plot_3d_uncertainty(bhs, edges, q_layers, "./q4_mrf_out/3d_uncertainty.png")

    print("Additional visualizations generated successfully!")

    os.makedirs("q4_mrf_out/layers", exist_ok=True)

    # 1) 几何（题面表 3）
    bhs = [
        Borehole("1",  500, 2000, 7),
        Borehole("2", 1500, 2000, 7),
        Borehole("3", 2500, 2000, 7),
        Borehole("4",  500, 1000, 5),   # 孔4较浅
        Borehole("5", 1500, 1000, 7),
        Borehole("6", 2500, 1000, 7),
    ]

    # 2) presence：你统计的“每米层是否有裂缝”的勾选（1/0/None），长度=7
    presence: Dict[str, List[Optional[int]]] = {
        "1": [1,0,0,0,0,0,0],
        "2": [1,1,1,1,1,1,1],
        "3": [0,1,1,1,1,1,1],
        "4": [1,1,1,1,1,None,None],   # 5–7 m 
        "5": [1,0,0,0,0,0,0],
        "6": [0,1,0,0,0,0,0],
    }



    pri = Priors(
        alpha_same=3.0,      # 证据强时仍给足
        alpha_partial=-1.5,  # 单侧证据强惩罚
        beta_near_layer=0.6, # 邻层协同降一半
        prior_unknown=0.10,  # 未知层更保守
        dir_pref_h=0.0, dir_pref_v=0.0,
        lambda_depth=0.3,    # 层间耦合弱化
        lambda_cross=0.2,    # 层内耦合弱化
        w_dist=0.0, corr_len_m=1.0,
        w_jrc=0.0, jrc_mode="off",
        iters=15, seed=42
    )
    # 绘图阈值
    thr = 0.75

    # 5) 推断
    edges, q_layers, nbrs = mean_field_infer(bhs, presence, pri, out_debug=True)

    # 6) 可视化（英文）
    for z, qz in q_layers.items():
        plot_layer(bhs, edges, qz, z, f"./q4_mrf_out/layers/layer_{z:02d}.png")
    plot_wire3d(bhs, edges, q_layers, thr=0.6, out_path="./q4_mrf_out/wire3d.png")

    # 7) 导出 CSV + 补孔建议
    rows = []
    for z,qz in q_layers.items():
        for eidx,(u,v,_,orient) in enumerate(edges):
            rows.append({
                "layer": f"{z}-{z+1}m",
                "edge": f"{bhs[u].id}-{bhs[v].id}",
                "orient": orient,
                "prob": float(qz[eidx])
            })
    pd.DataFrame(rows).to_csv("q4_mrf_out/edge_probs.csv", index=False)

    infill = uncertainty_and_infill(bhs, edges, q_layers, topk=3)
    with open("q4_mrf_out/infill_suggestions.txt","w",encoding="utf-8") as f:
        for i,(x,y,s) in enumerate(infill,1):
            f.write(f"#{i}: suggested infill at (x={x:.3f} m, y={y:.3f} m), score={s:.3f}, depth=7 m\n")
    print("Top-3 infill (x,y,score):", infill)
