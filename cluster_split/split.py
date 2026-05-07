import pandas as pd
import requests
import time
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit

# 1. 读取数据
train_df = pd.read_csv('../data/train.csv')
valid_df = pd.read_csv('../data/valid.csv')
full_df = pd.concat([train_df, valid_df]).drop_duplicates(subset=['pdbid'])

print(f"总数据量: {len(full_df)}")

# 2. 定义函数：获取 UniProt ID
# 同一个 UniProt ID 代表它们是同一种蛋白（比如都是胰岛素受体）
def get_uniprot_mapping(pdb_ids):
    url = "https://data.rcsb.org/graphql"
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          rcsb_polymer_entity_container_identifiers {
            reference_sequence_identifiers {
              database_name
              database_accession
            }
          }
        }
      }
    }
    """
    
    batch_size = 500
    id_to_uniprot = {}
    pdb_ids = [pid.upper() for pid in pdb_ids]
    
    for i in tqdm(range(0, len(pdb_ids), batch_size), desc="查询蛋白家族"):
        batch = pdb_ids[i:i+batch_size]
        try:
            response = requests.post(url, json={'query': query, 'variables': {'ids': batch}}, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if 'data' in data and 'entries' in data['data']:
                    for entry in data['data']['entries']:
                        pdb_id = entry['rcsb_id'].lower()
                        uniprot_id = "Unknown"
                        
                        # 尝试提取 UniProt ID
                        try:
                            polymers = entry['polymer_entities']
                            for poly in polymers:
                                refs = poly['rcsb_polymer_entity_container_identifiers']['reference_sequence_identifiers']
                                for ref in refs:
                                    if ref['database_name'] == 'UniProt':
                                        uniprot_id = ref['database_accession']
                                        break
                                if uniprot_id != "Unknown": break
                        except:
                            pass
                        
                        id_to_uniprot[pdb_id] = uniprot_id
        except Exception as e:
            print(f"Batch failed: {e}")
            
    return id_to_uniprot

# 3. 执行映射
pdb_ids = full_df['pdbid'].tolist()
uniprot_map = get_uniprot_mapping(pdb_ids)

# 将家族 ID 填入表格
full_df['family_id'] = full_df['pdbid'].apply(lambda x: uniprot_map.get(x.lower(), x.lower())) # 查不到就用 PDBID 自己当家族

# 统计一下有多少个家族
n_families = full_df['family_id'].nunique()
print(f"\n发现 {n_families} 个独立的蛋白家族 (UniProt ID)")

# 4. 执行“按组切分” (Group Split)
# 这就是核心：它保证同一个 family_id 绝不会跨越训练集和验证集
splitter = GroupShuffleSplit(test_size=0.08, n_splits=1, random_state=42)
train_idx, valid_idx = next(splitter.split(full_df, groups=full_df['family_id']))

new_train = full_df.iloc[train_idx]
new_valid = full_df.iloc[valid_idx]

# 5. 验证结果
print(f"\n划分完成!")
print(f"Train Set: {len(new_train)}")
print(f"Valid Set: {len(new_valid)}")

# 严谨性检查：看看有没有同一个家族混进两边
train_families = set(new_train['family_id'])
valid_families = set(new_valid['family_id'])
overlap = train_families.intersection(valid_families)
print(f"家族泄露数: {len(overlap)} (必须为 0)")

# 6. 保存
new_train[['pdbid', '-logKd/Ki']].to_csv('train_cluster_split.csv', index=False)
new_valid[['pdbid', '-logKd/Ki']].to_csv('valid_cluster_split.csv', index=False)