# 2_data_processing.py
import json, re, jieba, os
import urllib.request

STOP_FILE = r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\chinese_stopwords.txt'
if not os.path.exists(STOP_FILE):
    url = 'https://raw.githubusercontent.com/goto456/stopwords/master/cn_stopwords.txt'
    urllib.request.urlretrieve(url, STOP_FILE)
    print('已自动下载完整停用词表 ->', STOP_FILE)

STOP = set(l.strip() for l in open(STOP_FILE, encoding='utf-8') if l.strip())

def clean(txt):
    txt = re.sub(r'<[^>]+>|https?://\S+|[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：,.!?;:\s]', '', txt)
    return re.sub(r'\s+', ' ', txt).strip()

def split_sent(txt):
    return [s.strip() for s in re.split(r'[。！？；;!?\.…]+', txt) if s.strip()]

def seg(sent, filt=True):
    words = [w for w in jieba.lcut(sent) if re.match(r'^[\u4e00-\u9fa5a-zA-Z0-9]+$', w.strip())]
    return [w for w in words if w not in STOP] if filt else words

def is_real_article(content):
    return not content.strip().startswith("网易首页应用")

def format_time(time_str):
    match = re.search(r'(\d{4})年(\d{1,2})月(\d{1,2})日', time_str)
    if match:
        year, month, day = match.groups()
        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
    return time_str

def proc_one(item):
    if not is_real_article(item.get('content', '')):
        return None
    
    item["time"] = format_time(item.get("time", ""))
    
    cont = clean(item.get('content', ''))
    sents = split_sent(cont)
    seg_filt = [seg(s, True) for s in sents if seg(s, True)]
    
    return {**item, 'clean': cont, 'sents': sents, 'words': seg_filt}

def load(path):
    return json.load(open(path, encoding='utf-8'))

def extract_sentences(processed_data):
    sentences_data = []
    sentence_id = 0
    
    for doc_id, doc in enumerate(processed_data):
        if 'sents' in doc and doc['sents']:
            for sent_idx, sentence in enumerate(doc['sents']):
                sentences_data.append({
                    'sentence_id': sentence_id,
                    'doc_id': doc_id,
                    'doc_url': doc.get('url', ''),
                    'doc_title': doc.get('title', ''),
                    'doc_time': doc.get('time', ''),
                    'sentence_idx': sent_idx,
                    'sentence_text': sentence,
                    'words': doc['words'][sent_idx] if 'words' in doc and sent_idx < len(doc['words']) else []
                })
                sentence_id += 1
    
    return sentences_data

def main(in_file=r'C:\Users\Xiting\Project_py\nlp\search_engine\data\raw\163_news.json', 
         out_file=r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\processed_filtered.json',
         sentences_file=r'C:\Users\Xiting\Project_py\nlp\search_engine\data\processed\sentences.json'):
    jieba.initialize()
    
    raw_data = load(in_file)
    print(f'加载原始数据：{len(raw_data)} 条')
    
    processed_data = []
    for i, item in enumerate(raw_data):
        processed_item = proc_one(item)
        if processed_item:
            processed_data.append(processed_item)
        
        if (i + 1) % 100 == 0:
            print(f'  正在处理... 已完成 {i + 1}/{len(raw_data)} 条')
    
    json.dump(processed_data, open(out_file, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'处理完成：{len(raw_data)} 条原始数据 -> {len(processed_data)} 条有效数据')
    print(f'完整数据保存至：{out_file}')
    
    sentences_data = extract_sentences(processed_data)
    json.dump(sentences_data, open(sentences_file, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'提取句子：{len(sentences_data)} 个句子')
    print(f'句子数据保存至：{sentences_file}')
    
    print(f'\n统计信息：')
    print(f'  文档数量：{len(processed_data)}')
    print(f'  句子总数：{len(sentences_data)}')
    print(f'  平均每个文档句子数：{len(sentences_data)/len(processed_data):.2f}' if processed_data else 0)
    
    print(f'\n句子示例（前5个）：')
    for i, sent in enumerate(sentences_data[:5]):
        print(f'  句子 {i+1}: {sent["sentence_text"][:50]}...')

if __name__ == '__main__':
    main()