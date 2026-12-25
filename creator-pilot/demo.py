"""Offline retrieval and routing pilot. No model calls or publishing."""
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from stratum.rag.store import KnowledgeStore
from stratum.skills.loader import SkillRegistry

ROOT = Path(__file__).resolve().parent
FOLLOW_UP = {
    '人工核对': '交作者确认权益或交易情况。',
    '检查资源': '请作者核实本期入口是否仍可访问。',
    '追问': '你用的是哪个版本的剪辑软件呀？',
    '待补资料': '本期没有找到可引用的说明。',
}


def read_rows(filename):
    with (ROOT / filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def route(video, question, rules, store):
    for action in ('人工核对', '检查资源', '追问'):
        if any(word in question for word in rules[action]):
            return action
    topics = [name for name, words in rules['topics'].items()
              if any(word in question for word in words)]
    if len(topics) != 1:
        return '待补资料'
    topic = topics[0]
    hits = store.search(question + ' ' + topic, doc_filter=video + '/', top_k=4)
    for hit in hits:
        if hit.doc_path.startswith(video + '/') and topic in hit.snippet:
            return hit.doc_path
    return '待补资料'


def run(folder):
    skills = SkillRegistry.discover(ROOT, user_skills_dir=folder, extra_dirs=[ROOT / 'skills'])
    _, resource = skills.read_resource('comment-triage', 'references/rules.json')
    rules = json.loads(resource)
    sources = {s['key']: s for s in read_rows('sources.csv') if s['status'] == 'current'}
    comments = read_rows('comments.csv')
    store = KnowledgeStore(folder / 'index.sqlite')
    try:
        for key, item in sources.items():
            store.index_text(key, item['text'])
        results = [route(row['video'], row['comment'], rules, store) for row in comments]
    finally:
        store.close()

    counts = Counter(results)
    labeled = [(row['expected'], result) for row, result in zip(comments, results) if row.get('expected')]
    correct = sum(a == b for a, b in labeled)
    drafts = sum(counts[key] for key in sources)
    lines = ['# 剪辑教程评论审核单', '',
             f'模拟评论 {len(results)} 条，其中 {drafts} 条有原文可供审核。所有建议均未发布。', '',
             '## 优先处理', '']
    for key, count in counts.most_common():
        if key in sources and count >= 2:
            video = key.split('/')[0]
            lines.append(f'- 第 {video} 期有 {count} 条提问指向同一处。置顶候选为「{sources[key]["text"]}」')
            if any(r['video'] == video and a == '检查资源' for r, a in zip(comments, results)):
                lines.append('  - 本期有资源失效反馈，请先核实入口再置顶。')
    lines += ['', '## 逐条审核', '', '| 视频 | 评论 | 处理 | 原文或建议 |', '|---|---|---|---|']
    for row, result in zip(comments, results):
        if result in sources:
            action, note = sources[result]['location'], sources[result]['text']
        else:
            action, note = result, FOLLOW_UP[result]
        cells = [row['video'], row['comment'], action, note]
        lines.append('| ' + ' | '.join(c.replace('|', '｜').replace(chr(10), ' ') for c in cells) + ' |')
    lines += ['', f'手写样例中有 {correct}/{len(labeled)} 条与预设来源或分流一致。只测试规则和检索，不代表真实采纳率。']
    (ROOT / 'review.md').write_text(chr(10).join(lines) + chr(10), encoding='utf-8')
    print(f'{correct}/{len(labeled)} matched, {drafts} drafts. See review.md')
    return correct == len(labeled)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        raise SystemExit(0 if run(Path(tmp)) else 1)
