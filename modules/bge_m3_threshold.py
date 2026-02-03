import torch
from sentence_transformers import SentenceTransformer
import numpy as np

POSITIVE_SAMPLES = [

    ("矿体", "矿石体"),
    ("矿脉", "矿化脉"),
    ("钻孔", "钻探孔"),
    ("围岩", "围岩蚀变带"),
    ("构造", "断裂构造"),
    ("岩体", "岩浆岩体"),
    ("矿化", "矿化蚀变"),
    ("采样", "取样化验"),
    ("储量", "资源储量"),
    ("探槽", "槽探工程"),
    ("坑道", "坑探工程"),
    ("化探", "土壤化探"),
    ("物探", "地球物理勘探"),
    ("断层", "断裂带"),
    ("节理", "裂隙"),
    ("蚀变", "蚀变带"),
    ("矿床", "矿体"),
    ("品位", "矿石品位"),
    ("石英脉", "石英脉型"),
    ("热液型", "热液矿床"),
    ("沉积型", "沉积矿床"),

    ("Cu-Co ore", "Copper-cobalt ore"),
    ("Au-1 Orebody", "Au-1 orebody"),
    ("Wanbaogou Gr.", "Wanbaogou Group"),
    ("F1 Fault", "F1 fault"),
    ("Plagiogranite", "plagiogranite"),
    ("Silicification", "silicification"),
    ("Indosinian", "Indosinian orogeny"),
    ("Fault", "fault zone"),
    ("Tensional", "tensional stress"),
]

NEGATIVE_SAMPLES = [
    ("矿体", "围岩"),
    ("矿脉", "品位"),
    ("钻孔", "采样"),
    ("石英脉", "岩体"),
    ("蚀变", "构造"),
    ("矿化", "储量"),
    ("探槽", "坑道"),
    ("化探", "物探"),
    ("断层", "节理"),
    ("石英脉型", "热液型"),
    ("围岩", "矿体"),
    ("品位", "厚度"),
    ("钻孔", "矿体"),
    ("构造", "矿化"),
    ("矿体", "矿脉"),
    ("围岩", "构造"),
    ("品位", "矿化"),
    ("钻孔", "围岩"),
    ("张性", "压性"),
    ("硅化", "绢云母化"),
    ("硫化物", "氧化物"),
    ("花岗岩", "玄武岩"),
    ("Cu-Co ore", "Copper-cobalt deposit"),
    ("Au-1 Orebody", "Au-I Orebody"),
    ("Wanbaogou Gr.", "Wanbaogou Formation"),
    ("F1 Fault", "F1 Fracture Zone"),
    ("Plagiogranite", "Monzogranite"),
    ("Silicification", "Sericitization"),
    ("Indosinian", "Yanshanian"),
    ("Fault", "Fold"),
    ("Tensional", "Compressional"),
]

def load_model():

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    print("加载 BGE-M3 模型...")
    model = SentenceTransformer('BAAI/bge-m3', device=device)
    return model

def compute_similarity(model, term1, term2):
  
    emb1 = model.encode(term1, normalize_embeddings=True)
    emb2 = model.encode(term2, normalize_embeddings=True)
    similarity = np.dot(emb1, emb2)
    return similarity

def calculate_metrics(results, threshold):
    
    tp = sum(1 for r in results if r['is_positive'] and r['should_merge'])
    fp = sum(1 for r in results if not r['is_positive'] and r['should_merge'])
    fn = sum(1 for r in results if r['is_positive'] and not r['should_merge'])
    tn = sum(1 for r in results if not r['is_positive'] and not r['should_merge'])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
    
    return {
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Accuracy': accuracy
    }

def run_experiment():
    """运行实验"""
    print("=" * 80)
    print("BGE-M3 阈值验证实验 - 地质术语相似度测试")
    print("=" * 80)
    
    print("\n加载模型...")
    model = load_model()
    
    print("\n计算相似度...")
    results = []
    
    print("\n【正样本】（应该被合并）")
    for i, (term1, term2) in enumerate(POSITIVE_SAMPLES, 1):
        sim = compute_similarity(model, term1, term2)
        results.append({
            'id': i,
            'term1': term1,
            'term2': term2,
            'similarity': sim,
            'is_positive': True,
        })
        print(f"{i:2d}. {term1:16s} <--> {term2:16s}  相似度: {sim:.4f}")
    
    print("\n【负样本】（不应该被合并）")
    for i, (term1, term2) in enumerate(NEGATIVE_SAMPLES, 1):
        sim = compute_similarity(model, term1, term2)
        results.append({
            'id': i + 20,
            'term1': term1,
            'term2': term2,
            'similarity': sim,
            'is_positive': False,
        })
        print(f"{i+20:2d}. {term1:16s} <--> {term2:16s}  相似度: {sim:.4f}")
    
    return results

def generate_detail_table(results):
    """生成详细结果表格"""
    print("\n" + "=" * 80)
    print("表 1: 正负样本相似度分布")
    print("=" * 80)
    print(f"{'ID':<4}{'类型':<8}{'术语对':<35}{'相似度':<10}")
    print("-" * 80)
    
    for r in results:
        pair = f"{r['term1']} <--> {r['term2']}"
        type_str = "正样本" if r['is_positive'] else "负样本"
        sim_str = f"{r['similarity']:.4f}"
        
        print(f"{r['id']:<4}{type_str:<8}{pair:<35}{sim_str:<10}")
    
    print("-" * 80)

def generate_threshold_analysis(results):
    """生成阈值分析表格"""
    print("\n" + "=" * 80)
    print("表 2: 不同阈值下的性能指标对比")
    print("=" * 80)
    print(f"{'阈值':<10}{'精确度':<12}{'召回率':<12}{'F1分数':<12}{'准确率':<12}{'误判数':<10}")
    print("-" * 80)
    
    thresholds = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    
    for threshold in thresholds:
        for r in results:
            r['should_merge'] = r['similarity'] >= threshold
        
        metrics = calculate_metrics(results, threshold)
        
        false_positives = metrics['FP']
        false_negatives = metrics['FN']
        
        print(f"{threshold:<10}{metrics['Precision']:.4f}    {metrics['Recall']:.4f}    {metrics['F1']:.4f}    {metrics['Accuracy']:.4f}    {false_positives + false_negatives}")
    
    print("-" * 80)
    print("注：误判数 = 误合并正样本数 + 误拒绝负样本数")

def analyze_threshold_selection(results):
    """分析阈值选择"""
    print("\n" + "=" * 80)
    print("阈值选择分析")
    print("=" * 80)
    
    print("\n【1. 相似度分布分析】")
    pos_sims = [r['similarity'] for r in results if r['is_positive']]
    neg_sims = [r['similarity'] for r in results if not r['is_positive']]
    
    print(f"\n正样本相似度统计:")
    print(f"  最小值: {min(pos_sims):.4f}")
    print(f"  最大值: {max(pos_sims):.4f}")
    print(f"  平均值: {np.mean(pos_sims):.4f}")
    print(f"  中位数: {np.median(pos_sims):.4f}")
    
    print(f"\n负样本相似度统计:")
    print(f"  最小值: {min(neg_sims):.4f}")
    print(f"  最大值: {max(neg_sims):.4f}")
    print(f"  平均值: {np.mean(neg_sims):.4f}")
    print(f"  中位数: {np.median(neg_sims):.4f}")

if __name__ == "__main__":
    results = run_experiment()
    generate_detail_table(results)
    generate_threshold_analysis(results)
    analyze_threshold_selection(results)
    
    print("\n" + "=" * 80)
    print("=" * 80)
