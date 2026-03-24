import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import List, Any

def generate_bert_vectors(graph_objects: List[Any], model_name: str = "DeepChem/ChemBERTa-77M-MLM") -> List[Any]:
    """
    为包含SMILES属性的图对象生成BERT向量
    
    Args:
        graph_objects: 包含smiles属性的图对象列表
        model_name: 化学BERT模型名称，默认为ChemBERTa-77M-MLM
    
    Returns:
        添加了bert属性的图对象列表
    """
    # 检查是否有GPU可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载tokenizer和模型
    print(f"正在加载模型: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    # 收集所有SMILES字符串
    smiles_list = []
    valid_indices = []
    
    for i, obj in enumerate(graph_objects):
        if hasattr(obj, 'smiles') and obj.smiles is not None:
            smiles_list.append(obj.smiles)
            valid_indices.append(i)
        else:
            print(f"警告: 对象 {i} 没有smiles属性或smiles为空")
    
    if not smiles_list:
        print("错误: 没有找到有效的SMILES字符串")
        return graph_objects
    
    print(f"找到 {len(smiles_list)} 个有效的SMILES字符串")
    
    # 批量处理SMILES字符串
    bert_vectors = []
    batch_size = 32  # 可以根据内存调整批次大小
    
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch_smiles = smiles_list[i:i + batch_size]
            
            # 对SMILES进行编码
            try:
                encoded = tokenizer(
                    batch_smiles,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                
                # 将输入移到设备上
                input_ids = encoded['input_ids'].to(device)
                attention_mask = encoded['attention_mask'].to(device)
                
                # 获取BERT输出
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                
                # 使用[CLS]标记的输出作为分子表示
                # 取平均池化作为最终表示
                batch_vectors = []
                for j in range(len(batch_smiles)):
                    # 获取非填充token的表示
                    mask = attention_mask[j] == 1
                    if mask.sum() > 0:
                        # 对有效token的表示进行平均池化
                        pooled = outputs.last_hidden_state[j][mask].mean(dim=0)
                    else:
                        # 如果没有有效token，使用零向量
                        pooled = torch.zeros(outputs.last_hidden_state.size(-1))
                    
                    batch_vectors.append(pooled.cpu().numpy())
                
                bert_vectors.extend(batch_vectors)
                print(f"已处理 {min(i + batch_size, len(smiles_list))}/{len(smiles_list)} 个SMILES")
                
            except Exception as e:
                print(f"处理批次 {i//batch_size + 1} 时出错: {e}")
                # 为出错的批次添加零向量
                for _ in range(len(batch_smiles)):
                    bert_vectors.append(np.zeros(model.config.hidden_size))
    
    # 将BERT向量添加到对应的图对象中
    for idx, vector in zip(valid_indices, bert_vectors):
        graph_objects[idx].bert = vector
    
    print(f"成功为 {len(valid_indices)} 个图对象生成了BERT向量")
    return graph_objects

def generate_bert_vectors_single(graph_object: Any, model_name: str = "DeepChem/ChemBERTa-77M-MLM") -> Any:
    """
    为单个图对象生成BERT向量
    
    Args:
        graph_object: 包含smiles属性的图对象
        model_name: 化学BERT模型名称
    
    Returns:
        添加了bert属性的图对象
    """
    return generate_bert_vectors([graph_object], model_name)[0]

# 示例使用函数
def example_usage():
    """
    示例：如何使用generate_bert_vectors函数
    """
    # 假设我们有一些图对象
    class MockGraphObject:
        def __init__(self, smiles):
            self.smiles = smiles
    
    # 创建示例数据
    sample_objects = [
        MockGraphObject("CCO"),  # 乙醇
        MockGraphObject("CC(C)O"),  # 异丙醇
        MockGraphObject("c1ccccc1"),  # 苯
    ]
    
    # 生成BERT向量
    objects_with_bert = generate_bert_vectors(sample_objects)
    
    # 检查结果
    for i, obj in enumerate(objects_with_bert):
        print(f"对象 {i}: SMILES={obj.smiles}, BERT向量形状={obj.bert.shape if hasattr(obj, 'bert') else 'None'}")

if __name__ == "__main__":
    example_usage()
