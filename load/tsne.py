import torch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from typing import List, Any, Union, Literal
import warnings

def reduce_bert_dimensions(
    dataset: List[Any], 
    target_dim: int = 128, 
    method: Literal["pca", "tsne"] = "pca",
    random_state: int = 42,
    **kwargs
) -> List[Any]:
    """
    将数据集中每个数据的bert属性降维到指定维度，并覆盖原来的数据
    
    Args:
        dataset: 包含bert属性的数据对象列表
        target_dim: 目标降维后的维度，默认为128
        method: 降维方法，"pca" 或 "tsne"，默认为"pca"
        random_state: 随机种子，用于结果复现
        **kwargs: 传递给降维方法的额外参数
    
    Returns:
        降维后的数据集（原地修改，同时返回）
    """
    # 检查数据集是否为空
    if not dataset:
        print("警告: 数据集为空")
        return dataset
    
    # 收集所有有效的BERT向量
    bert_vectors = []
    valid_indices = []
    
    for i, data_obj in enumerate(dataset):
        if hasattr(data_obj, 'bert') and data_obj.bert is not None:
            bert_vectors.append(data_obj.bert)
            valid_indices.append(i)
        else:
            print(f"警告: 数据对象 {i} 没有bert属性或bert为空")
    
    if not bert_vectors:
        print("错误: 没有找到有效的BERT向量")
        return dataset
    
    print(f"找到 {len(bert_vectors)} 个有效的BERT向量")
    
    # 转换为numpy数组
    bert_vectors = np.array(bert_vectors)
    original_dim = bert_vectors.shape[1]
    
    print(f"原始BERT向量维度: {original_dim}")
    print(f"目标降维维度: {target_dim}")
    
    # 检查目标维度是否合理
    if target_dim >= original_dim:
        print(f"警告: 目标维度 {target_dim} 大于或等于原始维度 {original_dim}，将使用原始维度")
        target_dim = original_dim
    
    # 数据标准化
    scaler = StandardScaler()
    bert_vectors_scaled = scaler.fit_transform(bert_vectors)
    
    # 执行降维
    if method.lower() == "pca":
        print("使用PCA进行降维...")
        reducer = PCA(n_components=target_dim, random_state=random_state, **kwargs)
        reduced_vectors = reducer.fit_transform(bert_vectors_scaled)
        
        # 打印解释方差比
        explained_variance_ratio = reducer.explained_variance_ratio_
        cumulative_variance = np.sum(explained_variance_ratio)
        print(f"PCA解释方差比: {cumulative_variance:.4f}")
        
    elif method.lower() == "tsne":
        print("使用t-SNE进行降维...")
        # t-SNE参数设置
        tsne_params = {
            'n_components': target_dim,
            'random_state': random_state,
            'perplexity': min(30, len(bert_vectors) - 1),  # perplexity不能超过样本数-1
            'n_iter': 1000,
            'learning_rate': 'auto'
        }
        # 更新用户提供的参数
        tsne_params.update(kwargs)
        
        reducer = TSNE(**tsne_params)
        reduced_vectors = reducer.fit_transform(bert_vectors_scaled)
        
    else:
        raise ValueError(f"不支持的降维方法: {method}。支持的方法: 'pca', 'tsne'")
    
    print(f"降维完成，新维度: {reduced_vectors.shape[1]}")
    
    # 将降维后的向量覆盖原来的bert属性
    for idx, reduced_vector in zip(valid_indices, reduced_vectors):
        dataset[idx].bert = reduced_vector
    
    print(f"成功为 {len(valid_indices)} 个数据对象更新了BERT向量")
    
    return dataset

def reduce_bert_dimensions_with_visualization(
    dataset: List[Any], 
    target_dim: int = 2, 
    method: Literal["pca", "tsne"] = "tsne",
    random_state: int = 42,
    plot: bool = True,
    **kwargs
) -> List[Any]:
    """
    将BERT向量降维到2D或3D用于可视化，并覆盖原来的数据
    
    Args:
        dataset: 包含bert属性的数据对象列表
        target_dim: 目标降维后的维度，建议为2或3用于可视化
        method: 降维方法，"pca" 或 "tsne"，默认为"tsne"
        random_state: 随机种子
        plot: 是否绘制可视化图
        **kwargs: 传递给降维方法的额外参数
    
    Returns:
        降维后的数据集
    """
    if target_dim not in [2, 3]:
        warnings.warn(f"可视化通常使用2D或3D，当前维度为{target_dim}")
    
    # 执行降维
    reduced_dataset = reduce_bert_dimensions(
        dataset, target_dim, method, random_state, **kwargs
    )
    
    # 可视化（如果启用且维度为2或3）
    if plot and target_dim in [2, 3]:
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            # 收集降维后的向量
            reduced_vectors = []
            for data_obj in reduced_dataset:
                if hasattr(data_obj, 'bert') and data_obj.bert is not None:
                    reduced_vectors.append(data_obj.bert)
            
            if reduced_vectors:
                reduced_vectors = np.array(reduced_vectors)
                
                plt.figure(figsize=(10, 8))
                
                if target_dim == 2:
                    plt.scatter(reduced_vectors[:, 0], reduced_vectors[:, 1], alpha=0.6)
                    plt.xlabel('Component 1')
                    plt.ylabel('Component 2')
                else:  # target_dim == 3
                    ax = plt.axes(projection='3d')
                    ax.scatter(reduced_vectors[:, 0], reduced_vectors[:, 1], reduced_vectors[:, 2], alpha=0.6)
                    ax.set_xlabel('Component 1')
                    ax.set_ylabel('Component 2')
                    ax.set_zlabel('Component 3')
                
                plt.title(f'{method.upper()} 降维可视化 (维度: {target_dim})')
                plt.tight_layout()
                plt.show()
                
        except ImportError:
            print("警告: matplotlib未安装，无法进行可视化")
    
    return reduced_dataset

# 示例使用函数
def example_usage():
    """
    示例：如何使用降维函数
    """
    # 创建模拟数据
    class MockDataObject:
        def __init__(self, bert_vector):
            self.bert = bert_vector
    
    # 创建示例数据集（高维BERT向量）
    np.random.seed(42)
    sample_dataset = [
        MockDataObject(np.random.randn(768)) for _ in range(100)
    ]
    
    print("原始数据示例:")
    print(f"数据集大小: {len(sample_dataset)}")
    print(f"BERT向量维度: {sample_dataset[0].bert.shape}")
    
    # 使用PCA降维到128维
    print("\n=== 使用PCA降维到128维 ===")
    reduced_dataset_pca = reduce_bert_dimensions(
        sample_dataset.copy(), 
        target_dim=128, 
        method="pca"
    )
    print(f"降维后BERT向量维度: {reduced_dataset_pca[0].bert.shape}")
    
    # 使用t-SNE降维到2维用于可视化
    print("\n=== 使用t-SNE降维到2维 ===")
    reduced_dataset_tsne = reduce_bert_dimensions(
        sample_dataset.copy(), 
        target_dim=2, 
        method="tsne"
    )
    print(f"降维后BERT向量维度: {reduced_dataset_tsne[0].bert.shape}")

if __name__ == "__main__":
    example_usage()
