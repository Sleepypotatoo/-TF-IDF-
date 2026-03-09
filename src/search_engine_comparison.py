# search_engine_comparison_v2.py
import json, time, numpy as np, jieba
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SearchEngineBase:
    def __init__(self, max_features=3000, ngram_range=(1, 2)):
        self.vectorizer = None
        self.matrix = None
        self.sentences_data = []
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.stop_words = set()

    def load_sentences(self):
        with open(r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\sentences.json',
                  'r', encoding='utf-8') as f:
            self.sentences_data = json.load(f)
        print(f'成功加载 {len(self.sentences_data)} 个句子')
        return True

    def preprocess_text(self, text):
        if not isinstance(text, str):
            return ""
        words = [w for w in jieba.lcut(text) if w.strip() and w not in self.stop_words and 1 <= len(w) <= 20]
        return ' '.join(words)

class TFIDFSearchEngine(SearchEngineBase):
    def init_search_engine(self):
        if not self.load_sentences():
            return False
        texts = [self.preprocess_text(item['sentence_text']) for item in self.sentences_data]
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features, min_df=2, max_df=0.8,
            ngram_range=self.ngram_range, analyzer='word',
            use_idf=True, smooth_idf=True, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(texts)
        print(f'TF-IDF矩阵形状: {self.matrix.shape}')
        # 计算并输出稀疏度
        total_elements = self.matrix.shape[0] * self.matrix.shape[1]
        sparsity = 100 - (self.matrix.nnz / total_elements) * 100
        print(f'TF-IDF稀疏度: {sparsity:.2f}%')
        return True

    def search(self, query, top_k=10, min_similarity=0.01):
        query_vec = self.vectorizer.transform([self.preprocess_text(query)])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(scores[i], self.sentences_data[i]) for i in top_idx if scores[i] >= min_similarity]

class BOWSearchEngine(SearchEngineBase):
    def init_search_engine(self):
        if not self.load_sentences():
            return False
        texts = [self.preprocess_text(item['sentence_text']) for item in self.sentences_data]
        self.vectorizer = CountVectorizer(
            max_features=self.max_features, min_df=2, max_df=0.8,
            ngram_range=self.ngram_range, analyzer='word')
        self.matrix = self.vectorizer.fit_transform(texts)
        print(f'BOW矩阵形状: {self.matrix.shape}')
        # 计算并输出稀疏度
        total_elements = self.matrix.shape[0] * self.matrix.shape[1]
        sparsity = 100 - (self.matrix.nnz / total_elements) * 100
        print(f'BOW稀疏度: {sparsity:.2f}%')
        return True

    def search(self, query, top_k=10, min_similarity=0.01):
        query_vec = self.vectorizer.transform([self.preprocess_text(query)])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(scores[i], self.sentences_data[i]) for i in top_idx if scores[i] >= min_similarity]

class Comparator:
    def __init__(self):
        self.engines = {
            'TF-IDF': TFIDFSearchEngine(),
            'BOW': BOWSearchEngine()
        }

    def init_all(self):
        for name, engine in self.engines.items():
            print(f'\n初始化 {name} …')
            assert engine.init_search_engine(), f'{name} 初始化失败'
        return self

    def timeit(self, func, *args, **kw):
        t0 = time.perf_counter()
        ret = func(*args, **kw)
        return (time.perf_counter() - t0) * 1000, ret

    def single_query(self, query, top_k=5):
        print(f'\n>>> 查询：{query}')
        results = {}
        for name, engine in self.engines.items():
            ms, res = self.timeit(engine.search, query, top_k)
            results[name] = {'time_ms': ms, 'topk': res}
            print(f'{name:6s} | {ms:5.2f} ms | 首条相似度 {res[0][0]:.4f}')

        # 排序一致性： Kendall's tau 简化版
        tfidf_order = [it[1]['doc_id'] for it in results['TF-IDF']['topk']]
        bow_order = [it[1]['doc_id'] for it in results['BOW']['topk']]
        common = set(tfidf_order) & set(bow_order)
        tau = 1 - 2 * sum(np.sign(tfidf_order.index(x) - bow_order.index(x))
                          for x in common if x in bow_order) / max(1, len(common)) ** 2
        print(f'排序一致性(Kendall tau) = {tau:.2f}  （1=完全一致，-1=完全相反）')
        return results

    def test_suite(self, queries):
        print('=' * 60)
        for q in queries:
            self.single_query(q)
        print('=' * 60)

# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------
if __name__ == '__main__':
    queries = [
        '人工智能',
        '博物馆文物修复',
        '中国芯片技术发展现状',
        '数字经济在人工智能时代的应用前景',
        '文化展览与文物保护的关系'
    ]
    Comparator().init_all().test_suite(queries)