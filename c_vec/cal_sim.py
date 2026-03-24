import torch
import numpy as np
from torch_geometric.data import Data
from scipy.spatial.distance import cosine, euclidean, cityblock, chebyshev
from sklearn.metrics.pairwise import cosine_similarity

def calculate_similarity(vec1, vec2, method='cosine'):
    """
    计算两个向量的相似度，提供多种相似度计算方法
    
    Args:
        vec1: 第一个向量 (numpy array, torch tensor, or list)
        vec2: 第二个向量 (numpy array, torch tensor, or list)
        method: 相似度计算方法，可选值：
            - 'cosine': 余弦相似度 (范围: -1 到 1)
            - 'cosine_distance': 余弦距离 (范围: 0 到 2)
            - 'euclidean': 欧几里得距离 (范围: 0 到 +∞)
            - 'euclidean_similarity': 欧几里得相似度 (范围: 0 到 1)
            - 'manhattan': 曼哈顿距离 (范围: 0 到 +∞)
            - 'manhattan_similarity': 曼哈顿相似度 (范围: 0 到 1)
            - 'chebyshev': 切比雪夫距离 (范围: 0 到 +∞)
            - 'pearson': 皮尔逊相关系数 (范围: -1 到 1)
            - 'dot_product': 点积 (范围: -∞ 到 +∞)
            - 'jaccard': 杰卡德相似度 (范围: 0 到 1，适用于二进制向量)
    
    Returns:
        float: 相似度值
    """
    # 转换为numpy数组
    if isinstance(vec1, torch.Tensor):
        vec1 = vec1.detach().cpu().numpy()
    if isinstance(vec2, torch.Tensor):
        vec2 = vec2.detach().cpu().numpy()
    
    vec1 = np.array(vec1).flatten()
    vec2 = np.array(vec2).flatten()
    
    # 检查向量长度是否相同
    if len(vec1) != len(vec2):
        raise ValueError("两个向量的长度必须相同")
    
    # 检查向量是否为空
    if len(vec1) == 0:
        raise ValueError("向量不能为空")
    
    if method == 'cosine':
        # 余弦相似度
        return cosine_similarity([vec1], [vec2])[0][0]
    
    elif method == 'cosine_distance':
        # 余弦距离
        return cosine(vec1, vec2)
    
    elif method == 'euclidean':
        # 欧几里得距离
        return euclidean(vec1, vec2)
    
    elif method == 'euclidean_similarity':
        # 欧几里得相似度 (1 / (1 + distance))
        dist = euclidean(vec1, vec2)
        return 1 / (1 + dist)
    
    elif method == 'manhattan':
        # 曼哈顿距离
        return cityblock(vec1, vec2)
    
    elif method == 'manhattan_similarity':
        # 曼哈顿相似度 (1 / (1 + distance))
        dist = cityblock(vec1, vec2)
        return 1 / (1 + dist)
    
    elif method == 'chebyshev':
        # 切比雪夫距离
        return chebyshev(vec1, vec2)
    
    elif method == 'pearson':
        # 皮尔逊相关系数
        return np.corrcoef(vec1, vec2)[0, 1]
    
    elif method == 'dot_product':
        # 点积
        return np.dot(vec1, vec2)
    
    elif method == 'jaccard':
        # 杰卡德相似度 (适用于二进制向量)
        # 将向量二值化
        vec1_binary = (vec1 > 0).astype(int)
        vec2_binary = (vec2 > 0).astype(int)
        
        intersection = np.sum(vec1_binary & vec2_binary)
        union = np.sum(vec1_binary | vec2_binary)
        
        if union == 0:
            return 1.0  # 两个向量都是零向量
        return intersection / union
    
    else:
        raise ValueError(f"不支持的相似度计算方法: {method}")