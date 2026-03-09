# 1_data_collection.py
import requests, time, json, re, csv, os
from bs4 import BeautifulSoup
from urllib.parse import urljoin

def crawl_163_news():
    """专门爬取网易新闻"""
    news_list = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    }
    
    channels = [
        "https://news.163.com/",
        "https://tech.163.com/",
        "https://culture.163.com/",
        "https://news.163.com/domestic/"
    ]
    
    news_count = 0
    
    for channel_url in channels:
        try:
            print(f"\n正在访问: {channel_url}")
            response = requests.get(channel_url, headers=headers, timeout=15)
            response.encoding = 'utf-8'
            
            if response.status_code != 200:
                print(f"  请求失败: {response.status_code}")
                continue
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 查找所有可能的新闻链接
            all_links = []
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                text = a_tag.get_text(strip=True)
                
                if (('article' in href or 'news.163.com' in href) and 
                    '.html' in href and 
                    len(text) > 6):
                    
                    full_url = href if href.startswith('http') else urljoin('https://news.163.com/', href)
                    
                    if full_url not in [link[0] for link in all_links]:
                        all_links.append((full_url, text))
            
            print(f"  找到 {len(all_links)} 个潜在新闻链接")
            
            # 限制爬取数量
            max_links = min(50, len(all_links))
            print(f"  准备爬取前 {max_links} 个链接")
            
            for i, (url, title) in enumerate(all_links[:max_links]):
                try:
                    print(f"  正在爬取 [{i+1}/{max_links}]: {title[:30]}...")
                    time.sleep(2)
                    
                    news_resp = requests.get(url, headers=headers, timeout=10)
                    news_resp.encoding = 'utf-8'
                    
                    if news_resp.status_code == 200:
                        news_soup = BeautifulSoup(news_resp.text, 'html.parser')
                        
                        # 网易新闻正文选择器
                        content_selectors = [
                            'div.post_text',
                            'div.post_body',
                            'div#content',
                            'div.article-content',
                            'div.article_body',
                            'div.article'
                        ]
                        
                        content = ""
                        for selector in content_selectors:
                            content_div = news_soup.select_one(selector)
                            if content_div:
                                paragraphs = content_div.find_all('p')
                                if paragraphs:
                                    content = '\n'.join([p.get_text(strip=True) for p in paragraphs])
                                    break
                        
                        # 提取发布时间
                        publish_time = ""
                        time_patterns = [
                            r'\d{4}年\d{1,2}月\d{1,2}日',
                            r'\d{4}-\d{2}-\d{2}',
                            r'\d{4}年\d{1,2}月\d{1,2}日 \d{1,2}:\d{2}',
                            r'\d{4}/\d{2}/\d{2}'
                        ]
                        
                        for pattern in time_patterns:
                            match = re.search(pattern, news_resp.text)
                            if match:
                                publish_time = match.group()
                                break
                        
                        if not publish_time:
                            publish_time = time.strftime("%Y年%m月%d日")
                        
                        if content and len(content) > 150:
                            news_count += 1
                            news_list.append({
                                'id': news_count,
                                'title': title,
                                'content': content[:2000],
                                'url': url,
                                'time': publish_time,
                                'source': '网易新闻'
                            })
                            print(f"    成功获取 ({len(content)}字符)")
                        
                except Exception as e:
                    print(f"    爬取失败: {str(e)[:50]}")
                    continue
                
        except Exception as e:
            print(f"访问频道失败: {str(e)[:50]}")
            continue
    
    return news_list

def save_news_data(news_list, filename=r'C:\Users\Xiting\Project_py\nlp\search_engine\data\raw\163_news.json'):
    """保存新闻数据"""
    if not news_list:
        print("没有获取到数据，无法保存")
        return False
    
    # 保存为JSON
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(news_list, f, ensure_ascii=False, indent=2)
    
    # 保存为CSV
    csv_filename = filename.replace('.json', '.csv')
    with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'title', 'content', 'url', 'time', 'source'])
        
        for news in news_list:
            clean_content = news['content'].replace('\n', ' ').replace(',', '，')[:500]
            writer.writerow([
                news['id'],
                news['title'],
                clean_content,
                news['url'],
                news['time'],
                news['source']
            ])
    
    print(f"已保存 {len(news_list)} 条新闻到 {filename} 和 {csv_filename}")
    return True

def main():
    print("开始爬取网易新闻...")
    news_data = crawl_163_news()
    
    print(f"\n爬取完成！共获取 {len(news_data)} 条新闻。")
    
    if news_data:
        print("\n前10条新闻标题:")
        for i, news in enumerate(news_data[:10]):
            print(f"{i+1}. {news['title'][:40]}... [{news['source']}]")
        
        save_news_data(news_data)
        
        if os.path.exists('163_news.json'):
            file_size = os.path.getsize('163_news.json') / 1024
            print(f"\n数据文件大小: {file_size:.1f} KB")
            
            print("\n数据预览 (第一条新闻的部分内容):")
            print("-" * 50)
            if news_data:
                print(f"标题: {news_data[0]['title']}")
                print(f"来源: {news_data[0]['source']}")
                print(f"时间: {news_data[0]['time']}")
                print(f"内容预览: {news_data[0]['content'][:100]}...")
                print(f"URL: {news_data[0]['url']}")
            print("-" * 50)
    else:
        print("未获取到任何新闻数据。")

if __name__ == "__main__":
    main()