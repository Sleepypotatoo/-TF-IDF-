graph TD
%% 数据层
subgraph 数据层
A[网易新闻爬虫] --> B[数据预处理]
B --> C[分词与清洗]
C --> D[停用词过滤]
end

    %% 算法层
    subgraph 算法层
        D --> E[TF-IDF向量化]
        E --> F[n-gram特征]
        F --> G[余弦相似度计算]
    end

    %% 应用层
    subgraph 应用层
        H[Web交互界面] --> I[查询输入]
        I --> G
        G --> J[结果排序]
        J --> K[匹配关键词高亮]
        K --> L[结果展示]
    end

    %% 跨层数据流
    L --> H
