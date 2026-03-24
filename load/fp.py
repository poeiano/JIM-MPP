import numpy as np
from typing import List, Any, Union, Optional
import warnings

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors, AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    warnings.warn("RDKit not available. Please install RDKit to use molecular fingerprints.")


def generate_fingerprints(
    data_list: List[Any], 
    fingerprint_type: str = "morgan",
    radius: int = 2,
    n_bits: int = 2048,
    use_features: bool = False,
    use_chirality: bool = False
) -> List[Any]:
    """
    根据列表中每个元素的SMILES属性生成分子指纹
    
    Args:
        data_list: 包含smiles属性的对象列表
        fingerprint_type: 指纹类型，支持 "morgan", "maccs", "topological", "atompair", "torsion"
        radius: Morgan指纹的半径（仅对Morgan指纹有效）
        n_bits: 指纹的位数（仅对Morgan指纹有效）
        use_features: 是否使用原子特征（仅对Morgan指纹有效）
        use_chirality: 是否考虑手性（仅对Morgan指纹有效）
    
    Returns:
        添加了fingerprint属性的对象列表
        
    Raises:
        ImportError: 如果RDKit未安装
        ValueError: 如果输入数据无效或指纹类型不支持
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for molecular fingerprint generation. Please install it using: pip install rdkit")
    
    if not data_list:
        raise ValueError("输入列表不能为空")
    
    if fingerprint_type not in ["morgan", "maccs", "topological", "atompair", "torsion"]:
        raise ValueError(f"不支持的指纹类型: {fingerprint_type}. 支持的类型: morgan, maccs, topological, atompair, torsion")
    
    print(f"正在为 {len(data_list)} 个分子生成 {fingerprint_type} 指纹...")
    
    processed_objects = []
    valid_count = 0
    invalid_count = 0
    
    for i, obj in enumerate(data_list):
        # 创建对象的副本以避免修改原始对象
        new_obj = obj.clone() if hasattr(obj, 'clone') else obj
        
        try:
            # 检查是否有smiles属性
            if not hasattr(obj, 'smiles') or obj.smiles is None:
                print(f"警告: 对象 {i} 没有smiles属性或smiles为空")
                new_obj.fingerprint = None
                invalid_count += 1
                processed_objects.append(new_obj)
                continue
            
            # 从SMILES创建分子对象
            mol = Chem.MolFromSmiles(obj.smiles)
            if mol is None:
                print(f"警告: 无法解析SMILES: {obj.smiles}")
                new_obj.fingerprint = None
                invalid_count += 1
                processed_objects.append(new_obj)
                continue
            
            # 根据指纹类型生成指纹
            if fingerprint_type == "morgan":
                fingerprint = AllChem.GetMorganFingerprintAsBitVect(
                    mol, radius=radius, nBits=n_bits, 
                    useFeatures=use_features, useChirality=use_chirality
                )
            elif fingerprint_type == "maccs":
                fingerprint = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
            elif fingerprint_type == "topological":
                fingerprint = rdMolDescriptors.RDKFingerprint(mol)
            elif fingerprint_type == "atompair":
                fingerprint = rdMolDescriptors.GetAtomPairFingerprintAsBitVect(mol)
            elif fingerprint_type == "torsion":
                fingerprint = rdMolDescriptors.GetTopologicalTorsionFingerprintAsBitVect(mol)
            
            # 转换为numpy数组
            fingerprint_array = np.array(fingerprint, dtype=np.float32)
            new_obj.fingerprint = fingerprint_array
            valid_count += 1
            
        except Exception as e:
            print(f"警告: 处理对象 {i} 时出错: {str(e)}")
            new_obj.fingerprint = None
            invalid_count += 1
        
        processed_objects.append(new_obj)
    
    print(f"指纹生成完成: {valid_count} 个成功, {invalid_count} 个失败")
    return processed_objects


def generate_morgan_fingerprints(
    data_list: List[Any], 
    radius: int = 2, 
    n_bits: int = 2048,
    use_features: bool = False,
    use_chirality: bool = False
) -> List[Any]:
    """
    生成Morgan指纹的便捷函数
    
    Args:
        data_list: 包含smiles属性的对象列表
        radius: Morgan指纹的半径
        n_bits: 指纹的位数
        use_features: 是否使用原子特征
        use_chirality: 是否考虑手性
    
    Returns:
        添加了fingerprint属性的对象列表
    """
    return generate_fingerprints(
        data_list, 
        fingerprint_type="morgan",
        radius=radius,
        n_bits=n_bits,
        use_features=use_features,
        use_chirality=use_chirality
    )


def generate_maccs_fingerprints(data_list: List[Any]) -> List[Any]:
    """
    生成MACCS指纹的便捷函数
    
    Args:
        data_list: 包含smiles属性的对象列表
    
    Returns:
        添加了fingerprint属性的对象列表
    """
    return generate_fingerprints(data_list, fingerprint_type="maccs")


def get_fingerprint_info(fingerprint_type: str = "morgan") -> dict:
    """
    获取不同指纹类型的信息
    
    Args:
        fingerprint_type: 指纹类型
    
    Returns:
        包含指纹信息的字典
    """
    info = {
        "morgan": {
            "description": "Morgan指纹 (ECFP-like)",
            "size": "可配置 (默认2048位)",
            "parameters": ["radius", "n_bits", "use_features", "use_chirality"],
            "use_case": "最常用的分子指纹，适合大多数应用"
        },
        "maccs": {
            "description": "MACCS指纹",
            "size": "166位",
            "parameters": [],
            "use_case": "结构化的分子指纹，适合结构相似性分析"
        },
        "topological": {
            "description": "拓扑指纹 (RDKit)",
            "size": "可配置",
            "parameters": [],
            "use_case": "基于分子拓扑结构的指纹"
        },
        "atompair": {
            "description": "原子对指纹",
            "size": "可配置",
            "parameters": [],
            "use_case": "基于原子对距离的指纹"
        },
        "torsion": {
            "description": "扭转角指纹",
            "size": "可配置",
            "parameters": [],
            "use_case": "基于分子扭转角的指纹"
        }
    }
    
    return info.get(fingerprint_type, {"error": "不支持的指纹类型"})


# 使用示例
if __name__ == "__main__":
    # 示例用法
    class MockMolecule:
        def __init__(self, smiles):
            self.smiles = smiles
        
        def clone(self):
            return MockMolecule(self.smiles)
    
    # 创建示例数据
    sample_data = [
        MockMolecule("CCO"),  # 乙醇
        MockMolecule("CC(=O)O"),  # 乙酸
        MockMolecule("c1ccccc1"),  # 苯
    ]
    
    try:
        # 生成Morgan指纹
        result = generate_morgan_fingerprints(sample_data, radius=2, n_bits=1024)
        
        for i, obj in enumerate(result):
            if obj.fingerprint is not None:
                print(f"分子 {i+1} ({obj.smiles}): 指纹维度 {obj.fingerprint.shape}")
            else:
                print(f"分子 {i+1} ({obj.smiles}): 指纹生成失败")
        
        # 显示指纹信息
        print("\n指纹类型信息:")
        for fp_type in ["morgan", "maccs", "topological"]:
            info = get_fingerprint_info(fp_type)
            print(f"{fp_type}: {info['description']}")
            
    except ImportError:
        print("RDKit未安装，无法运行示例")
