import torch
import numpy as np
from torch_geometric.data import Data
from scipy.spatial.distance import cosine, euclidean, cityblock, chebyshev
from sklearn.metrics.pairwise import cosine_similarity
from .cal_sim import calculate_similarity
from .n_net import get_node_embeddings

def catch_c_vec(pyg_list, n, attribute_name=None, similarity_method='cosine', threshold=None, 
                     generate_embeddings=False, embedding_dimensions=16, embedding_params=None):
    """
    将PyG对象列表按n个为一组进行划分，不足n个的最后一组会被舍弃
    如果指定了属性名，则计算每个组内两两间的相似度并生成n×n矩阵
    如果启用嵌入生成，则根据相似度矩阵生成节点嵌入并写回PyG样本中
    
    Args:
        pyg_list: PyG对象组成的列表
        n: 每组的大小
        attribute_name: 要计算相似度的属性名，如果为None则只进行分组
        similarity_method: 相似度计算方法，默认为'cosine'
        threshold: 相似度阈值，如果提供则进行二值化：大于阈值的设为1，否则设为0
        generate_embeddings: 是否生成节点嵌入，默认为False
        embedding_dimensions: 嵌入维度，默认为16
        embedding_params: 嵌入生成参数字典，包含walk_length, num_walks等参数
    
    Returns:
        list: 更新后的PyG对象列表，只包含成功添加了c_vec属性的对象
    """
    if not isinstance(pyg_list, list):
        raise ValueError("输入必须是列表")
    
    if n <= 0:
        raise ValueError("n必须大于0")
    
    if len(pyg_list) == 0:
        return []
    
    # 设置默认嵌入参数
    if embedding_params is None:
        embedding_params = {
            'walk_length': 20,
            'num_walks': 100,
            'workers': 2,
            'window': 5,
            'min_count': 1,
            'batch_words': 4
        }
    
    # 计算完整的组数
    num_complete_groups = len(pyg_list) // n
    
    # 创建PyG对象的深拷贝，用于添加嵌入
    updated_pyg_list = []
    if generate_embeddings:
        import copy
        updated_pyg_list = copy.deepcopy(pyg_list)
    else:
        # 如果不生成嵌入，直接返回原始列表
        return pyg_list
    
    # 记录成功添加嵌入的对象索引
    successful_indices = set()
    
    for i in range(num_complete_groups):
        start_idx = i * n
        end_idx = start_idx + n
        group = pyg_list[start_idx:end_idx]
        
        # 如果指定了属性名，计算组内相似度矩阵
        if attribute_name is not None:
            similarity_matrix = _calculate_group_similarity_matrix(
                group, attribute_name, similarity_method, threshold
            )
            
            # 如果启用嵌入生成，根据相似度矩阵生成节点嵌入
            if generate_embeddings:
                try:
                    # 将相似度矩阵转换为邻接矩阵（二值化）
                    adjacency_matrix = (similarity_matrix > 0.5).astype(int)
                    # 确保对角线为1（自连接）
                    np.fill_diagonal(adjacency_matrix, 1)
                    
                    # 生成节点嵌入
                    node_embeddings = get_node_embeddings(
                        adjacency_matrix, 
                        dimensions=embedding_dimensions,
                        **embedding_params
                    )
                    
                    # 将嵌入写回对应的PyG对象
                    for j, embedding in enumerate(node_embeddings):
                        obj_idx = start_idx + j
                        if obj_idx < len(updated_pyg_list):
                            # 将嵌入转换为numpy数组并添加为c_vec属性
                            updated_pyg_list[obj_idx].c_vec = np.array(embedding, dtype=np.float64)
                            successful_indices.add(obj_idx)
                    
                except Exception as e:
                    print(f"警告: 为组 {i} 生成嵌入时出错: {e}")
                    # 如果嵌入生成失败，为组内对象添加零向量
                    for j in range(n):
                        obj_idx = start_idx + j
                        if obj_idx < len(updated_pyg_list):
                            updated_pyg_list[obj_idx].c_vec = np.zeros(embedding_dimensions, dtype=np.float64)
                            successful_indices.add(obj_idx)
    
    # 只返回成功添加了c_vec属性的对象
    result_list = []
    for idx in sorted(successful_indices):
        if idx < len(updated_pyg_list):
            result_list.append(updated_pyg_list[idx])
    
    return result_list


def _calculate_group_similarity_matrix(group, attribute_name, similarity_method, threshold=None):
    """
    计算一个组内所有对象两两间的相似度矩阵
    
    Args:
        group: 包含n个PyG对象的列表
        attribute_name: 要计算相似度的属性名
        similarity_method: 相似度计算方法
        threshold: 相似度阈值，如果提供则进行二值化：大于阈值的设为1，否则设为0
    
    Returns:
        numpy.ndarray: n×n的相似度矩阵
    """
    n = len(group)
    similarity_matrix = np.zeros((n, n))
    
    # 提取所有对象的指定属性
    attributes = []
    for obj in group:
        if not hasattr(obj, attribute_name):
            raise ValueError(f"对象中不存在属性 '{attribute_name}'")
        
        attr_value = getattr(obj, attribute_name)
        
        # 转换为numpy数组
        if isinstance(attr_value, torch.Tensor):
            attr_value = attr_value.detach().cpu().numpy()
        elif not isinstance(attr_value, np.ndarray):
            attr_value = np.array(attr_value)
        
        attributes.append(attr_value)
    
    # 计算两两间的相似度
    for i in range(n):
        for j in range(n):
            if i == j:
                # 对角线元素设为1（自己与自己的相似度）
                similarity_matrix[i, j] = 1.0
            else:
                # 计算相似度
                similarity = calculate_similarity(
                    attributes[i], attributes[j], similarity_method
                )
                
                # 如果提供了阈值，进行二值化
                if threshold is not None:
                    similarity_matrix[i, j] = 1.0 if similarity > threshold else 0.0
                else:
                    similarity_matrix[i, j] = similarity
    
    return similarity_matrix


def get_similarity_by_index(similarity_matrix, i, j):
    """
    根据矩阵位置索引获取相似度值
    
    Args:
        similarity_matrix: n×n的相似度矩阵
        i: 第一个对象的索引
        j: 第二个对象的索引
    
    Returns:
        float: 相似度值
    """
    if i >= similarity_matrix.shape[0] or j >= similarity_matrix.shape[1]:
        raise IndexError(f"索引超出范围: ({i}, {j}), 矩阵形状: {similarity_matrix.shape}")
    
    return similarity_matrix[i, j]


def get_group_similarity_stats(similarity_matrix):
    """
    获取组内相似度统计信息
    
    Args:
        similarity_matrix: n×n的相似度矩阵
    
    Returns:
        dict: 包含统计信息的字典
    """
    # 提取上三角矩阵（不包括对角线）
    n = similarity_matrix.shape[0]
    upper_triangle = []
    for i in range(n):
        for j in range(i + 1, n):
            upper_triangle.append(similarity_matrix[i, j])
    
    upper_triangle = np.array(upper_triangle)
    
    return {
        'mean': np.mean(upper_triangle),
        'std': np.std(upper_triangle),
        'min': np.min(upper_triangle),
        'max': np.max(upper_triangle),
        'median': np.median(upper_triangle)
    }


