"""
LeRobot v2.1 数据集合并工具
同时处理 meta/ 和 data/ 两部分

用法:
    python merge_lerobot.py <输出目录> <数据集目录1> <数据集目录2> ...

示例:
    python merge_lerobot.py merged_dataset sample_blue_clean sample_green_clean

    
python Data_collection/vitamin_b_data_collection_pipeline/merge_lerobot.py \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk000 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk001 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk002 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk003 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk004 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk005 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk006 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk007 \
/home/ckyljl/.cache/huggingface/lerobot/eric/blue_clean_middle_0608_chunk008 



python Data_collection/vitamin_b_data_collection_pipeline/merge_lerobot.py \
/home/ckyljl/.cache/huggingface/lerobot/eric/white_smash_right_0611 \
/home/ckyljl/.cache/huggingface/lerobot/eric/white_smash_right_0611_chunk000 \
/home/ckyljl/.cache/huggingface/lerobot/eric/white_smash_right_0611_chunk001

每个数据集目录结构:
    <dataset>/
    ├── meta/
    │   ├── info.json
    │   ├── tasks.jsonl
    │   ├── episodes.jsonl
    │   └── episodes_stats.jsonl
    └── data/
        └── chunk-000/
            ├── episode_000000.parquet
            └── ...

合并逻辑:
    - tasks         : 按字符串去重，重新分配 task_index
    - episodes      : episode_index 全局递增，task_index 映射到新值
    - episodes_stats: episode_index / index / task_index 统计值同步更新
    - info.json     : total_episodes / total_frames / total_tasks 累加
    - parquet       : episode_index / index / task_index 字段同步更新，图像数据不动
"""

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def save_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

def find_parquet(ds_dir: Path, ep_idx: int) -> Path | None:
    chunk = ep_idx // 1000
    path = ds_dir / 'data' / f'chunk-{chunk:03d}' / f'episode_{ep_idx:06d}.parquet'
    if path.exists():
        return path
    for p in (ds_dir / 'data').rglob(f'episode_{ep_idx:06d}.parquet'):
        return p
    return None


# ──────────────────────────────────────────────────────────────
# 主合并函数
# ──────────────────────────────────────────────────────────────

def merge_datasets(dataset_dirs: list[Path], output_dir: Path):
    # ── 第一步：收集全局 task 映射 ──
    task_str_to_new_idx: dict[str, int] = {}
    merged_tasks: list[dict] = []
    ds_task_remaps: list[dict[int, int]] = []

    for ds_dir in dataset_dirs:
        tasks = load_jsonl(ds_dir / 'meta' / 'tasks.jsonl')
        local_remap: dict[int, int] = {}
        for t in tasks:
            ts = t['task']
            if ts not in task_str_to_new_idx:
                new_idx = len(merged_tasks)
                task_str_to_new_idx[ts] = new_idx
                merged_tasks.append({'task_index': new_idx, 'task': ts})
            local_remap[t['task_index']] = task_str_to_new_idx[ts]
        ds_task_remaps.append(local_remap)

    # ── 第二步：逐数据集处理 episodes + stats + parquet ──
    merged_episodes: list[dict] = []
    merged_episodes_stats: list[dict] = []
    base_info: dict[str, Any] | None = None

    global_episode_index = 0
    global_frame_offset = 0

    for ds_dir, task_remap in zip(dataset_dirs, ds_task_remaps):
        meta_dir = ds_dir / 'meta'
        info     = json.loads((meta_dir / 'info.json').read_text())
        episodes = load_jsonl(meta_dir / 'episodes.jsonl')
        stats    = load_jsonl(meta_dir / 'episodes_stats.jsonl')
        stats_by_old_idx = {s['episode_index']: s for s in stats}

        print(f"\n处理数据集: {ds_dir.name}  ({len(episodes)} episodes)")

        for ep in episodes:
            old_ep_idx = ep['episode_index']
            new_ep_idx = global_episode_index
            ep_length  = ep['length']

            # ── episodes.jsonl ──
            new_task_refs = [
                task_str_to_new_idx.get(t, t) if isinstance(t, str)
                else task_remap.get(t, t)
                for t in ep['tasks']
            ]
            merged_episodes.append({
                'episode_index': new_ep_idx,
                'tasks': new_task_refs,
                'length': ep_length,
            })

            # ── episodes_stats.jsonl ──
            if old_ep_idx in stats_by_old_idx:
                s     = stats_by_old_idx[old_ep_idx]
                new_s = json.loads(json.dumps(s))
                new_s['episode_index'] = new_ep_idx
                inner = new_s['stats']

                if 'episode_index' in inner:
                    inner['episode_index'].update({
                        'min': [new_ep_idx], 'max': [new_ep_idx],
                        'mean': [float(new_ep_idx)],
                    })
                if 'index' in inner:
                    for key in ('min', 'max', 'mean'):
                        inner['index'][key] = [inner['index'][key][0] + global_frame_offset]
                if 'task_index' in inner:
                    old_ti = round(inner['task_index']['mean'][0])
                    new_ti = task_remap.get(old_ti, old_ti)
                    inner['task_index'].update({
                        'min': [new_ti], 'max': [new_ti],
                        'mean': [float(new_ti)],
                    })
                merged_episodes_stats.append(new_s)

            # ── parquet ──
            src = find_parquet(ds_dir, old_ep_idx)
            if src is None:
                print(f"  ⚠️  找不到 episode_{old_ep_idx:06d}.parquet，跳过")
            else:
                table = pq.read_table(src)
                df    = table.to_pandas()

                df['episode_index'] = new_ep_idx
                df['index']         = df['index'] + global_frame_offset
                if 'task_index' in df.columns:
                    df['task_index'] = df['task_index'].map(
                        lambda x: task_remap.get(int(x), int(x))
                    )

                new_chunk = new_ep_idx // 1000
                out_dir   = output_dir / 'data' / f'chunk-{new_chunk:03d}'
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path  = out_dir / f'episode_{new_ep_idx:06d}.parquet'
                pq.write_table(
                    pa.Table.from_pandas(df, schema=table.schema, preserve_index=False),
                    out_path,
                    compression='snappy',
                )
                print(f"  ep{old_ep_idx:03d} → ep{new_ep_idx:03d}  "
                      f"frames [{global_frame_offset}~{global_frame_offset + ep_length - 1}]  ✓")

            global_episode_index += 1
            global_frame_offset  += ep_length

        # ── info.json 累加 ──
        if base_info is None:
            base_info = json.loads(json.dumps(info))
            base_info['total_episodes'] = 0
            base_info['total_frames']   = 0
            base_info['total_tasks']    = 0
        base_info['total_episodes'] += info['total_episodes']
        base_info['total_frames']   += info['total_frames']

    # ── 第三步：写出 meta ──
    base_info['total_tasks'] = len(merged_tasks)
    base_info['splits']      = {'train': f'0:{base_info["total_episodes"]}'}

    out_meta = output_dir / 'meta'
    save_json(out_meta / 'info.json', base_info)
    save_jsonl(out_meta / 'tasks.jsonl', merged_tasks)
    save_jsonl(out_meta / 'episodes.jsonl', merged_episodes)
    save_jsonl(out_meta / 'episodes_stats.jsonl', merged_episodes_stats)

    print(f"\n✅ 合并完成 → {output_dir}")
    print(f"   总 episodes : {base_info['total_episodes']}")
    print(f"   总 frames   : {base_info['total_frames']}")
    print(f"   总 tasks    : {base_info['total_tasks']}")
    for t in merged_tasks:
        print(f"   task {t['task_index']}: {t['task']}")


# ──────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("用法: python merge_lerobot.py <输出目录> <数据集目录1> <数据集目录2> ...")
        print("示例: python merge_lerobot.py merged_dataset sample_blue_clean sample_green_clean")
        sys.exit(1)

    output_dir   = Path(sys.argv[1])
    dataset_dirs = [Path(p) for p in sys.argv[2:]]
    merge_datasets(dataset_dirs, output_dir)
