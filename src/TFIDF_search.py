# tfidf_search.py
import json
import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import jieba
import re
import time

class TFIDFSearch:
    def __init__(self, max_features=3000, ngram_range=(1, 2), **kw):
        self.vectorizer = None
        self.tfidf_matrix = None
        self.sentences_data = []
        self.max_features = max_features
        self.ngram_range = ngram_range

        jieba.initialize()
        self.stop_words = set()

        # 如果调用者给了 stopwords_file，直接加载
        if 'stopwords_file' in kw:
            self.load_stopwords(kw.pop('stopwords_file'))
    
    def load_sentences(self):
        """加载句子数据"""
        try:
            with open(r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\sentences.json',
                      'r', encoding='utf-8') as f:
                self.sentences_data = json.load(f)
            print(f"成功加载 {len(self.sentences_data)} 个句子")
            return True
        except Exception as e:
            print(f"加载句子数据失败: {e}")
            return False
    def load_stopwords(self, filepath):
        """从文件加载停用词"""
        try:
            print(f"📖 加载停用词文件: {filepath}")
            
            # 检查文件是否存在
            if not os.path.exists(filepath):
                print(f"❌ 停用词文件不存在: {filepath}")
                print("使用默认停用词")
                self._init_default_stopwords()
                return False
            
            # 根据文件扩展名选择加载方式
            if filepath.endswith('.txt'):
                with open(filepath, 'r', encoding='utf-8') as f:
                    # 读取所有行，跳过空行和注释行（以#开头的行）
                    stopwords = set()
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            stopwords.add(line)
            elif filepath.endswith('.json'):
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 如果JSON是列表，直接转换为集合
                    if isinstance(data, list):
                        stopwords = set(data)
                    # 如果JSON是字典，可能需要特殊处理
                    elif isinstance(data, dict):
                        # 尝试不同的键名
                        possible_keys = ['stopwords', 'stop_words', 'stopwords_list', 'words']
                        for key in possible_keys:
                            if key in data and isinstance(data[key], list):
                                stopwords = set(data[key])
                                break
                        else:
                            print(f"❌ JSON文件格式不支持: {filepath}")
                            self._init_default_stopwords()
                            return False
                    else:
                        print(f"❌ JSON文件格式不支持: {filepath}")
                        self._init_default_stopwords()
                        return False
            else:
                return False
            self.stop_words = stopwords
            print(f"✅ 成功加载 {len(self.stop_words)} 个停用词")
            return True
        
        except Exception as e:
            print(f"❌ 加载停用词文件失败: {e}")
            print("使用默认停用词")
            self._init_default_stopwords()
            return False
        
    def preprocess_text(self, text, remove_stop_words=True):
        """预处理文本：分词、过滤停用词"""
        if not isinstance(text, str):
            return ""
        # 分词
        words = jieba.lcut(text)
        
        filtered_words = []
        for word in words:
            # 移除空白字符
            word = word.strip()
            if not word:
                continue
            
            # 过滤停用词
            if remove_stop_words and word in self.stop_words:
                continue
            
            # 长度检查
            if len(word) < 1 or len(word) > 20:
                continue
            
            # 检查是否包含有效字符
            has_valid_char = False
            for char in word:
                # 允许：中文、英文、数字
                if ('\u4e00' <= char <= '\u9fff' or 
                    'a' <= char.lower() <= 'z' or 
                    '0' <= char <= '9'):
                    has_valid_char = True
                    break
            
            if has_valid_char:
                filtered_words.append(word)
        # 返回空格分隔的字符串
        return ' '.join(filtered_words)
    
    def init_search_engine(self):
        """初始化搜索引擎"""
        print("初始化TF-IDF搜索引擎...")
        
        # 加载数据
        if not self.load_sentences():
            return False
        
        # 准备文本
        texts = []
        print("预处理文本...")
        start_time = time.time()
        
        for i, item in enumerate(self.sentences_data):
            text = item.get('sentence_text', '')
            processed = self.preprocess_text(text)
            texts.append(processed)
            
            if i % 500 == 0 and i > 0:
                print(f"  已处理 {i} 个句子")
        
        print(f"文本预处理完成，耗时: {time.time() - start_time:.2f}秒")
        
        # 训练TF-IDF模型
        print("训练TF-IDF模型...")
        start_time = time.time()
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=2,           # 至少出现在2个文档中
            max_df=0.8,         # 最多出现在80%的文档中
            ngram_range=self.ngram_range,  # 考虑1-2个词的组合
            analyzer='word',
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True   # 使用1+log(tf)来平滑词频
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        print(f"TF-IDF模型训练完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"TF-IDF矩阵形状: {self.tfidf_matrix.shape}")
        print(f"词汇表大小: {len(self.vectorizer.get_feature_names_out())}")
        
        # 显示一些特征词
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"前20个特征词示例: {feature_names[:20]}")
        
        return True
    
    def search(self, query, top_k=10, min_similarity=0.01):
        """搜索"""
        if self.vectorizer is None or self.tfidf_matrix is None:
            print("错误: 搜索引擎未初始化")
            return []
        
        print(f"\n搜索查询: '{query}'")
        
        # 处理查询
        query_processed = self.preprocess_text(query)
        print(f"查询预处理后: '{query_processed}'")
        
        if not query_processed.strip():
            print("警告: 查询处理后为空")
            return []
        
        # 将查询转换为TF-IDF向量
        query_vector = self.vectorizer.transform([query_processed])
        
        # 计算相似度
        similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        
        # 获取相似度最高的索引
        top_indices = np.argsort(similarities)[::-1][:top_k * 2]  # 取两倍数量用于过滤
        
        # 收集结果
        results = []
        seen_docs = set()  # 避免重复文档
        
        for idx in top_indices:
            similarity = similarities[idx]
            
            # 过滤低相似度结果
            if similarity < min_similarity:
                continue
            
            item = self.sentences_data[idx]
            doc_key = item.get('doc_id', 0)
            
            # 避免同一文档重复出现
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)
            
            # 提取匹配的关键词（可选）
            query_words = set(query_processed.split())
            content_words = set(self.preprocess_text(item.get('sentence_text', '')).split())
            matched_keywords = list(query_words.intersection(content_words))
            
            results.append({
                'rank': len(results) + 1,
                'similarity': round(float(similarity), 4),
                'title': item.get('doc_title', '无标题'),
                'content': item.get('sentence_text', ''),
                'matched_keywords': matched_keywords[:10],  # 最多显示10个匹配词
                'doc_id': item.get('doc_id', 0),
                'sentence_id': item.get('sentence_id', 0),
                'time': item.get('doc_time', ''),
                'url': item.get('doc_url', '')
            })
            
            if len(results) >= top_k:
                break
        
        print(f"找到 {len(results)} 个相关结果")
        return results
    
    def analyze_model_performance(self, query_samples=None):
        """
        全面分析TF-IDF模型的性能
        包括：训练时间、查询时间、特征统计、检索效果评估等
        """
        
        if query_samples is None:
            # 默认测试查询集，涵盖不同领域
            query_samples = [
                "人工智能",  # 短关键词
                "科技发展",  # 复合词
                "人工智能在教育领域的应用",  # 长句子
                "最近有什么新闻",  # 模糊查询
                "北京天气怎么样"  # 不在数据集中
            ]
        
        print("\n" + "="*60)
        print("TF-IDF模型性能分析报告")
        print("="*60)
        
        # 1. 模型基本信息分析
        print("\n1. 模型基本信息:")
        print(f"   - 文档数量: {len(self.sentences_data)}")
        print(f"   - 特征维度: {self.tfidf_matrix.shape[1]}")
        print(f"   - 稀疏度: {self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1]) * 100:.2f}%")
        
        # 2. 特征词统计分析
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\n2. 特征词统计:")
        print(f"   - 特征词总数: {len(feature_names)}")
        
        # 分析n-gram分布
        unigrams = [w for w in feature_names if ' ' not in w]
        bigrams = [w for w in feature_names if w.count(' ') == 1]
        trigrams = [w for w in feature_names if w.count(' ') == 2]

        print(f"   - 一元词(unigram)数量: {len(unigrams)}")
        print(f"   - 二元词(bigram)数量: {len(bigrams)}")
        print(f"   - 三元词(trigram)数量: {len(trigrams)}")
        print(f"   - n-gram比例: unigram {len(unigrams)/len(feature_names)*100:.1f}%, bigram {len(bigrams)/len(feature_names)*100:.1f}%, trigram {len(trigrams)/len(feature_names)*100:.1f}%")
        
        # 3. IDF值分布分析
        if hasattr(self.vectorizer, 'idf_'):
            idf_values = self.vectorizer.idf_
            print(f"\n3. IDF值分布:")
            print(f"   - 平均IDF值: {np.mean(idf_values):.3f}")
            print(f"   - IDF标准差: {np.std(idf_values):.3f}")
            print(f"   - 最小IDF值: {np.min(idf_values):.3f} (词: {feature_names[np.argmin(idf_values)]})")
            print(f"   - 最大IDF值: {np.max(idf_values):.3f} (词: {feature_names[np.argmax(idf_values)]})")
            
            # IDF值分布统计
            idf_bins = [0, 1, 2, 3, 4, 5, float('inf')]
            for i in range(len(idf_bins)-1):
                count = np.sum((idf_values >= idf_bins[i]) & (idf_values < idf_bins[i+1]))
                percentage = count / len(idf_values) * 100
                print(f"   - IDF值在[{idf_bins[i]}, {idf_bins[i+1]})区间: {count}词 ({percentage:.1f}%)")
        
        # 4. 查询性能测试
        print(f"\n4. 查询性能测试 ({len(query_samples)}个查询):")
        total_time = 0
        results_list = []
        
        for i, query in enumerate(query_samples):
            start_time = time.time()
            results = self.search(query, top_k=5)
            query_time = (time.time() - start_time) * 1000  # 转换为毫秒
            
            total_time += query_time
            avg_similarity = np.mean([r['similarity'] for r in results]) if results else 0
            
            results_list.append({
                'query': query,
                'time_ms': query_time,
                'result_count': len(results),
                'avg_similarity': avg_similarity
            })
            
            print(f"   查询{i+1}: '{query}'")
            print(f"     响应时间: {query_time:.1f}ms")
            print(f"     返回结果: {len(results)}个")
            print(f"     平均相似度: {avg_similarity:.4f}")
        
        print(f"\n   平均查询时间: {total_time/len(query_samples):.1f}ms")
        
        # 5. 内存使用分析
        import sys
        print(f"\n5. 内存使用:")
        model_size = self._estimate_model_size()
        print(f"   - 估计模型大小: {model_size:.2f} MB")
        
        return {
            'feature_stats': {
                'total_features': len(feature_names),
                'unigrams': len(unigrams),
                'bigrams': len(bigrams),
                'sparsity': self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])
            },
            'query_performance': results_list,
            'avg_query_time': total_time / len(query_samples)
        }

    def _estimate_model_size(self):
        """估计模型占用的内存大小"""
        size = 0
        
        # TF-IDF矩阵
        if self.tfidf_matrix is not None:
            # 稀疏矩阵的非零元素
            size += self.tfidf_matrix.data.nbytes
            size += self.tfidf_matrix.indices.nbytes
            size += self.tfidf_matrix.indptr.nbytes
        
        # 句子数据
        if self.sentences_data is not None:
            # 粗略估计：假设每个句子平均100字符
            size += sum(len(str(item)) for item in self.sentences_data)
        
        # 词汇表
        if self.vectorizer is not None:
            feature_names = self.vectorizer.get_feature_names_out()
            size += sum(len(word.encode('utf-8')) for word in feature_names)
        
        return size / (1024 * 1024)  # 转换为MB
    
    def find_similar_documents(self, doc_index, top_k=5):
        """查找相似文档"""
        if self.tfidf_matrix is None:
            return []
        
        if doc_index < 0 or doc_index >= len(self.sentences_data):
            print(f"文档索引超出范围: {doc_index}")
            return []
        
        # 获取文档向量
        doc_vector = self.tfidf_matrix[doc_index:doc_index+1]
        
        # 计算相似度
        similarities = cosine_similarity(doc_vector, self.tfidf_matrix)[0]
        
        # 获取相似度最高的索引（排除自己）
        all_indices = np.argsort(similarities)[::-1]
        top_indices = [idx for idx in all_indices if idx != doc_index][:top_k]
        
        results = []
        for idx in top_indices:
            similarity = similarities[idx]
            item = self.sentences_data[idx]
            
            results.append({
                'rank': len(results) + 1,
                'similarity': round(float(similarity), 4),
                'title': item.get('doc_title', '无标题'),
                'content': item.get('sentence_text', ''),
                'doc_id': item.get('doc_id', 0),
                'sentence_id': item.get('sentence_id', 0)
            })
        
        return results
    
    def save_model(self, filepath):
        """保存TF-IDF模型"""
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'sentences_data': self.sentences_data
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f" 模型已保存到: {filepath}")
        print(f"   文件大小: {os.path.getsize(filepath) / 1024 / 1024:.2f} MB")
    
    def load_model(self, filepath):
        """加载TF-IDF模型"""
        try:
            if not os.path.exists(filepath):
                print(f"模型文件不存在: {filepath}")
                return False
            
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data['vectorizer']
            self.tfidf_matrix = model_data['tfidf_matrix']
            self.sentences_data = model_data['sentences_data']
            
            print(f"✅ 模型加载成功")
            print(f"   TF-IDF矩阵形状: {self.tfidf_matrix.shape}")
            print(f"   文档数量: {len(self.sentences_data)}")
            print(f"   词汇表大小: {len(self.vectorizer.get_feature_names_out())}")
            
            return True
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    

    def compare_idf_smoothing(self, test_queries, k_folds=3):
        """
        IDF平滑效果对比实验
        参数：
        - test_queries: 测试查询集
        - k_folds: K折交叉验证的折数
        """
        
        print("\n" + "="*60)
        print("IDF平滑效果对比实验")
        print("="*60)
        
        # 实验结果存储
        results = {
            'smooth': {'precision': [], 'recall': [], 'f1': [], 'map': []},
            'no_smooth': {'precision': [], 'recall': [], 'f1': [], 'map': []}
        }
        
        # 准备数据（句子级）
        sentences = [item['sentence_text'] for item in self.sentences_data]
        labels = [i for i in range(len(sentences))]  # 简化的标签
        
        # 创建数据划分（K折交叉验证）
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(sentences)):
            print(f"\n第 {fold+1}/{k_folds} 折实验:")
            
            # 训练数据
            train_sentences = [sentences[i] for i in train_idx]
            
            # 1. 训练带IDF平滑的模型
            print("  [1] 训练带IDF平滑的模型...")
            smooth_model = TfidfVectorizer(
                max_features=3000,
                min_df=2,
                max_df=0.8,
                ngram_range=(1, 2),
                smooth_idf=True,
                sublinear_tf=True
            )
            smooth_matrix = smooth_model.fit_transform(train_sentences)
            
            # 2. 训练不带IDF平滑的模型
            print("  [2] 训练不带IDF平滑的模型...")
            no_smooth_model = TfidfVectorizer(
                max_features=3000,
                min_df=2,
                max_df=0.8,
                ngram_range=(1, 2),
                smooth_idf=False,  # 关闭平滑
                sublinear_tf=True
            )
            no_smooth_matrix = no_smooth_model.fit_transform(train_sentences)
            
            # 3. 测试每个查询
            for query_idx, query in enumerate(test_queries[:10]):  # 测试前10个查询
                # 预处理查询
                query_processed = self.preprocess_text(query)
                
                # 使用smooth模型
                smooth_vector = smooth_model.transform([query_processed])
                smooth_similarities = cosine_similarity(smooth_vector, smooth_matrix)[0]
                
                # 使用no_smooth模型
                no_smooth_vector = no_smooth_model.transform([query_processed])
                no_smooth_similarities = cosine_similarity(no_smooth_vector, no_smooth_matrix)[0]
                
                # 评估指标计算（简化为相似度排名）
                smooth_top = np.argsort(smooth_similarities)[-10:][::-1]
                no_smooth_top = np.argsort(no_smooth_similarities)[-10:][::-1]
                
                # 这里简化评估：假设真实相关文档是相似度最高的前3个
                # 实际应用中应该有人工标注的相关性标签
                true_relevant = set(smooth_top[:3])  # 使用smooth模型的top3作为"真实"相关文档
                
                # 计算smooth模型的指标
                smooth_relevant = set(smooth_top[:5])
                smooth_precision = len(smooth_relevant & true_relevant) / 5
                smooth_recall = len(smooth_relevant & true_relevant) / 3
                
                # 计算no_smooth模型的指标
                no_smooth_relevant = set(no_smooth_top[:5])
                no_smooth_precision = len(no_smooth_relevant & true_relevant) / 5
                no_smooth_recall = len(no_smooth_relevant & true_relevant) / 3
                
                # 存储结果
                if smooth_precision > 0 and smooth_recall > 0:
                    smooth_f1 = 2 * smooth_precision * smooth_recall / (smooth_precision + smooth_recall)
                    results['smooth']['precision'].append(smooth_precision)
                    results['smooth']['recall'].append(smooth_recall)
                    results['smooth']['f1'].append(smooth_f1)
                
                if no_smooth_precision > 0 and no_smooth_recall > 0:
                    no_smooth_f1 = 2 * no_smooth_precision * no_smooth_recall / (no_smooth_precision + no_smooth_recall)
                    results['no_smooth']['precision'].append(no_smooth_precision)
                    results['no_smooth']['recall'].append(no_smooth_recall)
                    results['no_smooth']['f1'].append(no_smooth_f1)
        
        # 计算平均指标
        print("\n实验结果汇总:")
        print("-"*60)
        
        for model_type in ['smooth', 'no_smooth']:
            if results[model_type]['precision']:
                avg_precision = np.mean(results[model_type]['precision'])
                avg_recall = np.mean(results[model_type]['recall'])
                avg_f1 = np.mean(results[model_type]['f1'])
                
                print(f"\n{model_type.upper()} IDF 模型:")
                print(f"  平均准确率: {avg_precision:.4f}")
                print(f"  平均召回率: {avg_recall:.4f}")
                print(f"  平均F1分数: {avg_f1:.4f}")
                print(f"  样本数量: {len(results[model_type]['precision'])}")
        
        return results

    def demo_idf_smoothing_effect(self):
        """
        演示IDF平滑的具体效果 - 使用实际训练的模型
        """
        print("\n" + "="*60)
        print("IDF平滑效果具体示例 (基于实际模型)")
        print("="*60)
        
        if self.vectorizer is None:
            print("错误: 模型未训练")
            return
        
        # 使用实际训练的词汇表
        vocab = self.vectorizer.get_feature_names_out()
        smooth_idf = self.vectorizer.idf_
        
        # 获取模型配置
        config = {
            'vocab_size': len(vocab),
            'avg_idf': np.mean(smooth_idf),
            'min_idf': np.min(smooth_idf),
            'max_idf': np.max(smooth_idf)
        }
        
        print(f"\n当前模型配置:")
        print(f"  词汇表大小: {config['vocab_size']}")
        print(f"  平均IDF值: {config['avg_idf']:.3f}")
        print(f"  IDF范围: [{config['min_idf']:.3f}, {config['max_idf']:.3f}]")
        
        # 模拟创建一个无平滑的对比向量化器
        print("\n\n模拟IDF平滑对比实验:")
        print("-"*40)
        
        # 选择一些有代表性的词进行对比
        sample_words = []
        
        # 找一些常见词（低IDF）
        for word in ['技术', '发展', '中国', '你好']:
            if word in vocab:
                sample_words.append(word)
        
        # 找一些专业词（高IDF）
        for word in ['人工智能', '区块链', '量子计算']:
            if word in vocab:
                sample_words.append(word)
        
        # 随机选择一些其他词
        import random
        random_indices = random.sample(range(len(vocab)), min(10, len(vocab)))
        for idx in random_indices:
            word = vocab[idx]
            if word not in sample_words:
                sample_words.append(word)
        
        print(f"对比样本词 ({len(sample_words)}个): {sample_words[:5]}...")
        
        # 计算平滑和非平滑的IDF值
        N = len(self.sentences_data)
        
        print("\nIDF值对比 (部分示例):")
        print("-"*60)
        print(f"{'词语':<10} {'平滑IDF':<10} {'非平滑IDF':<10} {'差异(%)':<10}")
        print("-"*60)
        
        for word in sample_words[:15]:  # 只显示前15个
            if word in vocab:
                idx = list(vocab).index(word)
                # 平滑IDF（当前模型）
                smooth_val = smooth_idf[idx]
                
                # 计算文档频率（df）
                # 这里需要估算，实际可以计算每个词出现的文档数
                # 简化：假设IDF和df有近似关系
                # 实际公式：idf = log((N+1)/(df+1)) + 1
                # 可以反推df
                
                # 对于演示，我们假设一个非平滑的对比
                # 非平滑IDF公式：idf = log(N/df) + 1
                
                # 从平滑IDF反推df
                # smooth_idf = log((N+1)/(df+1)) + 1
                # => df = (N+1) / exp(smooth_idf - 1) - 1
                
                import math
                df_smooth = (N + 1) / math.exp(smooth_val - 1) - 1
                
                # 计算非平滑IDF
                if df_smooth > 0:
                    no_smooth_val = math.log(N / df_smooth) + 1
                else:
                    no_smooth_val = math.log(N / 0.5) + 1  # 避免除零
                
                diff_pct = (smooth_val - no_smooth_val) / no_smooth_val * 100
                
                print(f"{word:<10} {smooth_val:<10.4f} {no_smooth_val:<10.4f} {diff_pct:<10.2f}%")
        
        # 查询示例
        print("\n\n查询示例分析:")
        print("-"*60)
        
        test_queries = ["人工智能发展", "科技技术", "教育改革"]
        
        for query in test_queries:
            print(f"\n查询: '{query}'")
            query_processed = self.preprocess_text(query)
            
            if not query_processed.strip():
                print("  查询处理后为空，跳过")
                continue
            
            # 获取查询向量
            query_vector = self.vectorizer.transform([query_processed])
            query_array = query_vector.toarray()[0]
            
            # 找出权重最高的词
            nonzero_indices = np.nonzero(query_array)[0]
            if len(nonzero_indices) > 0:
                top_indices = nonzero_indices[np.argsort(query_array[nonzero_indices])[-3:][::-1]]
                
                print(f"  查询词: {query_processed}")
                print(f"  重要词及其权重:")
                for idx in top_indices:
                    word = vocab[idx]
                    weight = query_array[idx]
                    idf_val = smooth_idf[idx]
                    print(f"    - {word}: 权重={weight:.4f}, IDF={idf_val:.4f}")
            else:
                print(f"  查询词未在词汇表中: {query_processed}")


def main():
    """主函数：测试TF-IDF搜索引擎"""
    print("=" * 60)
    print("TF-IDF 搜索引擎测试")
    print("=" * 60)
    
    # 1. 指定你的停用词文件路径
    stopwords_file = r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\stopwords.txt'
    
    # 2. 创建搜索引擎实例（指定停用词文件）
    searcher = TFIDFSearch(
        max_features=3000,
        ngram_range=(1, 2),
        stopwords_file=stopwords_file
    )
    
    # 3. 初始化搜索引擎
    if not searcher.init_search_engine():
        print("❌ 搜索引擎初始化失败")
        return
    
    # 5. 保存模型
    model_path = 'data/models/tfidf_model.pkl'
    searcher.save_model(model_path)

    perf_report = searcher.analyze_model_performance()
    
    # 方法2：使用自定义查询集进行性能分析
    custom_queries = [
        "人工智能",
        "科技发展",
        "教育改革",
        "环境保护",
        "经济发展"
    ]
    perf_report_custom = searcher.analyze_model_performance(custom_queries)

        # 定义测试查询集
    test_queries = [
        "人工智能技术发展",           # 科技领域
        "教育改革方案",             # 教育领域
        "环境保护政策",             # 环境领域
        "经济发展趋势",             # 经济领域
        "科技创新能力",             # 综合查询
        "文化产业发展",             # 文化领域
        "疫情防控措施",             # 医疗领域
        "教育改革与创新",           # 复合查询
        "人工智能在教育中的应用",    # 长句子查询
        "可持续发展的绿色经济"       # 专业术语查询
    ]

    # 运行IDF平滑对比实验（简单演示版）
    print("\n" + "="*50)
    print("运行IDF平滑对比实验（演示版）...")
    print("="*50)
    searcher.demo_idf_smoothing_effect()

if __name__ == "__main__":
    main()