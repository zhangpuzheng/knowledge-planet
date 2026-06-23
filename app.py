#!/usr/bin/env python3
"""
📚 贾维斯知识星球 v2 - Web 展示
支持多个 Milvus 集合，点进书籍查看知识片段
"""
import os
import re
import time
import numpy as np
from threading import Lock
from flask import Flask, render_template, request, jsonify
from pymilvus import MilvusClient
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)
app.config['TITLE'] = '贾维斯知识星球'

MILVUS_URI = "http://127.0.0.1:19530"
COLLECTIONS = ["jarvis_knowledge", "feishu_docs"]

client = MilvusClient(uri=MILVUS_URI)

# 缓存
_cache = {'data': None, 'ts': 0, 'lock': Lock()}
CACHE_TTL = 60  # 秒


def load_all():
    """从所有集合加载数据，带缓存"""
    now = time.time()
    with _cache['lock']:
        if _cache['data'] and now - _cache['ts'] < CACHE_TTL:
            return _cache['data']

    data = []  # { collection, source, section, text, id }
    for coll in COLLECTIONS:
        if not client.has_collection(coll):
            continue
        try:
            random_vec = np.random.rand(512).astype(np.float32).tolist() if coll == 'jarvis_knowledge' else np.random.rand(768).astype(np.float32).tolist()
            results = client.search(coll, data=[random_vec], limit=10000,
                                    output_fields=['text', 'source', 'section', 'doc_name', 'doc_type'])
            for hit in results[0]:
                e = hit['entity']
                src = e.get('source') or e.get('doc_name') or '未知'
                sec = e.get('section') or ''
                txt = e.get('text', '')
                data.append({
                    'collection': coll,
                    'source': src,
                    'section': sec,
                    'text': txt,
                    'id': str(hit['id'])
                })
        except Exception as ex:
            app.logger.warning(f"集合 {coll} 查询异常: {ex}")

    with _cache['lock']:
        _cache['data'] = data
        _cache['ts'] = time.time()
    return data


def build_vectorizer(texts):
    def tokenizer(t):
        tokens = []
        for token in re.findall(r'[a-zA-Z0-9_]+', t):
            tokens.append(token.lower())
        for ch in t:
            if '\u4e00' <= ch <= '\u9fff':
                tokens.append(ch)
        return tokens
    v = TfidfVectorizer(tokenizer=tokenizer, lowercase=True, max_features=512, dtype=np.float32, norm='l2')
    v.fit(texts)
    return v


def query_vec(q, vectorizer):
    vec = vectorizer.transform([q]).toarray().astype(np.float32)
    if vec.shape[1] < 512:
        vec = np.pad(vec, ((0,0), (0,512-vec.shape[1])), mode='constant')
    return vec.tolist()


@app.route('/')
def index():
    return render_template('index.html', title=app.config['TITLE'])


@app.route('/api/collections')
def api_collections():
    """列出所有集合及统计"""
    return jsonify({'collections': COLLECTIONS})


@app.route('/api/books')
def api_books():
    """获取所有文档/来源分组"""
    data = load_all()
    books = {}
    for d in data:
        key = d['source']
        if key not in books:
            books[key] = {
                'name': key,
                'count': 0,
                'sections': set(),
                'collection': d['collection']
            }
        books[key]['count'] += 1
        books[key]['sections'].add(d['section'] or '(无标题)')
    for b in books.values():
        b['sections'] = list(b['sections'])[:30]
    return jsonify(sorted(books.values(), key=lambda x: -x['count']))


@app.route('/api/chunks')
def api_chunks():
    """获取某个文档的所有知识片段"""
    source = request.args.get('source', '')
    page = int(request.args.get('page', 1))
    page_size = int(request.args.get('page_size', 50))
    
    data = [d for d in load_all() if d['source'] == source]
    total = len(data)
    start = (page - 1) * page_size
    end = start + page_size
    page_data = data[start:end]
    
    items = []
    for d in page_data:
        items.append({
            'id': d['id'],
            'section': d['section'],
            'text': d['text'][:500],
            'collection': d['collection'],
        })
    
    return jsonify({
        'items': items,
        'total': total,
        'page': page,
        'page_size': page_size,
        'total_pages': (total + page_size - 1) // page_size,
    })


@app.route('/api/chunk_detail')
def api_chunk_detail():
    """获取单个知识片段详情"""
    chunk_id = request.args.get('id', '')
    source = request.args.get('source', '')
    if not chunk_id:
        return jsonify({'error': 'missing id'})
    
    data = load_all()
    for d in data:
        if d['id'] == chunk_id and d['source'] == source:
            return jsonify({
                'collection': d['collection'],
                'source': d['source'],
                'section': d['section'],
                'text': d['text'],
            })
    return jsonify({'error': 'not found'})


@app.route('/api/search')
def api_search():
    q = request.args.get('q', '').strip()
    limit = int(request.args.get('limit', 10))
    if not q:
        return jsonify({'results': []})
    
    data = load_all()
    if not data:
        return jsonify({'results': []})
    
    texts = [d['text'] for d in data]
    vectorizer = build_vectorizer(texts)
    qv = query_vec(q, vectorizer)
    
    coll_map = {}
    for d in data:
        coll_map.setdefault(d['collection'], []).append(d)
    
    # 在 jarvis_knowledge 里搜索（512维）
    all_results = []
    for coll_name, coll_data in coll_map.items():
        try:
            max_v = 512 if coll_name == 'jarvis_knowledge' else 768
            search_vec = qv
            if max_v > 512:
                search_vec = np.pad(np.array(qv[0][:512]), (0, max_v - 512), mode='constant').tolist()
                search_vec = [search_vec]
            
            r2 = client.search(coll_name, data=search_vec, limit=limit,
                               output_fields=['text', 'source', 'section'])
            for hit in r2[0]:
                all_results.append({
                    'collection': coll_name,
                    'source': hit['entity'].get('source', ''),
                    'section': hit['entity'].get('section', ''),
                    'text': hit['entity']['text'][:500],
                    'score': f"{hit['distance']:.3f}"
                })
        except:
            pass
    
    # 去重排序
    seen = set()
    dedup = []
    for r in sorted(all_results, key=lambda x: -float(x['score'])):
        key = r['text'][:100]
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    
    return jsonify({'results': dedup[:limit], 'query': q})


@app.route('/api/stats')
def api_stats():
    data = load_all()
    total = len(data)
    sources = {}
    for d in data:
        src = d['source']
        sources[src] = sources.get(src, 0) + 1
    return jsonify({
        'total_chunks': total,
        'total_books': len(sources),
        'books': sources,
        'collections': {c: client.get_collection_stats(c).get('row_count', 0) if client.has_collection(c) else 0 for c in COLLECTIONS}
    })


if __name__ == '__main__':
    os.makedirs(os.path.join(os.path.dirname(__file__), 'templates'), exist_ok=True)
    app.run(host='0.0.0.0', port=8899, debug=False)
