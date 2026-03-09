# web_app.py
import os
import sys
from flask import Flask, render_template, request, jsonify
import time
import json
from datetime import datetime

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
print(current_dir)
sys.path.insert(0, current_dir)

app = Flask(__name__, template_folder='templates')

# 全局搜索引擎实例
engine = None

# 导入TF-IDF搜索引擎
try:
    from TFIDF_search import TFIDFSearch
    print(" 成功导入TF-IDF搜索引擎模块")
    
    # 检查是否有停用词文件
    stopwords_file = r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\stopwords.txt'
    
    # 创建TF-IDF实例，指定停用词文件
    if os.path.exists(stopwords_file):
        print(f" 使用停用词文件: {stopwords_file}")
        engine = TFIDFSearch(
            max_features=3000,
            ngram_range=(1, 2),
            stopwords_file=stopwords_file
        )
    else:
        print(" 停用词文件不存在，使用默认设置")
        engine = TFIDFSearch(
            max_features=3000,
            ngram_range=(1, 2)
        )
    
    # 初始化搜索引擎
    if engine:
        print("🔄 初始化TF-IDF搜索引擎...")
        success = engine.init_search_engine()
        if success:
            print(" TF-IDF搜索引擎初始化成功")
        else:
            print(" TF-IDF搜索引擎初始化失败")
            engine = None
            
except ImportError as e:
    print(f" 导入TF-IDF失败: {e}")
    engine = None

def get_popular_searches():
    """获取热门搜索词条"""
    return [
        "人工智能",
        "文化展览", 
        "中国芯片技术",
        "博物馆文物",
        "数字经济",
        "文物修复",
        "科技创新",
        "教育发展",
        "医疗健康",
        "环境保护"
    ]

def get_search_history():
    """获取搜索历史"""
    history_file = os.path.join(current_dir, 'data', 'search_history.json')
    
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
                # 按最后搜索时间排序，最新的在前面
                history.sort(key=lambda x: x.get('last_searched', ''), reverse=True)
                return history[:10]  # 只返回最近的10条
        except Exception as e:
            print(f"读取搜索历史失败: {e}")
    
    return []

def save_search_history(query):
    """保存搜索历史"""
    history_file = os.path.join(current_dir, 'data', 'search_history.json')
    
    # 创建目录
    os.makedirs(os.path.dirname(history_file), exist_ok=True)
    
    # 读取现有历史
    history = []
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
        except Exception as e:
            print(f"读取搜索历史文件失败: {e}")
            history = []
    
    # 检查是否已存在
    existing_item = None
    for item in history:
        if item.get('query') == query:
            existing_item = item
            break
    
    now = datetime.now().isoformat()
    
    if existing_item:
        # 更新现有记录
        existing_item['count'] = existing_item.get('count', 0) + 1
        existing_item['last_searched'] = now
    else:
        # 添加新记录
        history.append({
            'query': query,
            'count': 1,
            'first_searched': now,
            'last_searched': now
        })
    
    # 限制历史记录数量
    if len(history) > 50:
        # 按最后搜索时间排序，保留最近的50条
        history.sort(key=lambda x: x.get('last_searched', ''), reverse=True)
        history = history[:50]
    
    # 保存历史记录
    try:
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存搜索历史失败: {e}")

@app.route('/')
def home():
    """首页"""
    print("访问首页")
    
    # 获取搜索历史
    search_history = get_search_history()
    
    # 获取引擎状态
    engine_status = "初始化中..."
    if engine:
        vocab_size = len(engine.vectorizer.get_feature_names_out())
        engine_status = f"TF-IDF引擎已就绪 (词汇表: {vocab_size}词)"
    else:
        engine_status = "引擎初始化失败"
    
    return render_template('index.html', 
                         popular_searches=get_popular_searches(),
                         search_history=search_history,
                         engine_status=engine_status)

@app.route('/search', methods=['GET', 'POST'])
def search():
    """搜索接口"""
    # 获取查询参数
    if request.method == 'POST':
        query = request.form.get('query', '').strip()
    else:
        query = request.args.get('q', '').strip()
    
    print(f"搜索查询: '{query}'")
    
    if not query:
        return render_template('index.html', 
                             error="请输入搜索词",
                             popular_searches=get_popular_searches(),
                             search_history=get_search_history())
    
    # 检查引擎是否可用
    if not engine:
        return render_template('index.html', 
                             error="搜索引擎初始化失败，请稍后再试",
                             popular_searches=get_popular_searches(),
                             search_history=get_search_history())
    
    # 执行搜索
    search_start_time = time.time()
    
    try:
        # TF-IDF搜索
        results = engine.search(query, top_k=15)
        search_strategy = "TF-IDF关键词搜索"
    except Exception as e:
        print(f"搜索时出错: {e}")
        results = []
        search_strategy = f"搜索出错: {str(e)[:50]}"
    
    search_time = (time.time() - search_start_time) * 1000  # 转换为毫秒
    
    # 保存搜索历史
    save_search_history(query)
    
    # 准备统计信息
    stats = {
        'query': query,
        'total_results': len(results),
        'search_time': f"{search_time:.1f}",
        'search_strategy': search_strategy,
        'engine_type': 'TF-IDF'
    }
    
    # 添加引擎相关信息
    if hasattr(engine, 'sentences_data'):
        stats['total_documents'] = len(engine.sentences_data)
    
    # 添加词汇表信息
    if hasattr(engine, 'vectorizer') and engine.vectorizer:
        stats['vocab_size'] = len(engine.vectorizer.get_feature_names_out())
    
    # 分析结果分布
    if results:
        similarities = [r['similarity'] for r in results]
        stats['avg_similarity'] = f"{sum(similarities)/len(similarities):.4f}"
        stats['max_similarity'] = f"{max(similarities):.4f}"
        stats['min_similarity'] = f"{min(similarities):.4f}"
    
    return render_template('index.html', 
                          results=results,
                          stats=stats,
                          query=query,
                          popular_searches=get_popular_searches(),
                          search_history=get_search_history())

if __name__ == '__main__':
    print("=" * 60)
    print("🌐 智能搜索引擎 Web 应用")
    print("✅ 使用引擎: TF-IDF (关键词搜索)")
    print("访问: http://localhost:5000")
    print("=" * 60)
    
    # 检查引擎状态
    if engine:
        vocab_size = len(engine.vectorizer.get_feature_names_out())
        print(f"✅ TF-IDF引擎已就绪，词汇表大小: {vocab_size}词")
    else:
        print("⚠️ 引擎初始化失败，请检查数据文件")
    
    app.run(debug=True, host='0.0.0.0', port=5000)