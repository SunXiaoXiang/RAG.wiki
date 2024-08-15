
## 1.1 什么是RAG

检索增强生成（Retrieval Augmented Generation, **RAG**）
RAG通常包括以下三个基本步骤：
- 索引：将文档库分割成较短的 **Chunk**，即文本块或文档片段，然后构建成向量索引。
- 检索：计算问题和 Chunks 的相似度，检索出若干个相关的 Chunk。
- 生成：将检索到的Chunks作为背景信息，生成问题的回答。

## 1.2 一个完整的RAG链路

线上接收到用户**`query`**后，RAG会先进行检索，然后将检索到的 **`Chunks`** 和 **`query`** 一并输入到大模型，进而回答用户的问题。
为了完成检索，需要离线将文档（ppt、word、pdf等）经过解析、切割甚至OCR转写，然后进行向量化存入数据库中。

### 1.2.1 离线计算

知识库中包含了多种类型的文件，如pdf、word、ppt等，这些 `文档`（Documents）需要提前被解析，然后切割成若干个较短的 `Chunk`，并且进行清洗和去重。
知识库中的所有 `Chunk` 都转成向量，这一步也称为 `向量化`（Vectorization）或者 `索引`（Indexing）。
`向量化` 需要事先构建一个 `向量模型`（Embedding Model），它的作用就是将一段 `Chunk` 转成 `向量`（Embedding）
由于知识库中的所有 `Chunk` 都需要进行 `向量化`，这会使得计算量非常大，因此这一过程通常是离线完成的。
随着新知识的不断存储，向量的数量也会不断增加。这就需要将这些向量存储到 `数据库` （DataBase）中进行管理，例如 [Milvus](https://milvus.io/) 中。
至此，离线计算就完成了。

### 1.2.2 在线计算

在实际使用RAG系统时，当给定一条用户 `查询`（Query），需要先从知识库中找到所需的知识，这一步称为 `检索`（Retrieval）。
在 `检索` 过程中，用户查询首先会经过向量模型得到相应的向量，然后与 `数据库` 中所有 `Chunk` 的向量计算相似度，最简单的例如 `余弦相似度`，然后得到最相近的一系列 `Chunk` 。
由于向量相似度的计算过程需要一定的时间，尤其是 `数据库` 非常大的时候。
这时，可以在检索之前进行 `召回`（Recall），即从 `数据库` 中快速获得大量大概率相关的 `Chunk`，然后只有这些 `Chunk` 会参与计算向量相似度。这样，计算的复杂度就从整个知识库降到了非常低。
`召回` 步骤不要求非常高的准确性，因此通常采用简单的基于字符串的匹配算法。由于这些算法不需要任何模型，速度会非常快，常用的算法有 `TF-IDF`，`BM25` 等。
另外，也有很多工作致力于实现更快的 `向量检索` ，例如 [faiss](https://github.com/facebookresearch/faiss)，[annoy](https://github.com/spotify/annoy)。

人们发现，随着知识库的增大，除了检索的速度变慢外，检索的效果也会出现退化，这是由于 `向量模型` 能力有限，而随着知识库的增大，已经超出了其容量，因此准确性就会下降。在这种情况下，相似度最高的结果可能并不是最优的。

为了解决这一问题，提升RAG效果，研究者提出增加一个二阶段检索——`重排` (Rerank)，即利用 `重排模型`（Reranker），使得越相似的结果排名更靠前。这样就能实现准确率稳定增长，即数据越多，效果越好

通常，为了与 `重排` 进行区分，一阶段检索有时也被称为 `精排` 。而在一些更复杂的系统中，在 `召回` 和 `精排` 之间还会添加一个 `粗排` 步骤。
综上所述，在整个 `检索` 过程中，计算量的顺序是 `召回` > `精排` > `重排`，而检索效果的顺序则是 `召回` < `精排` < `重排` 。
当这一复杂的 `检索` 过程完成后，我们就会得到排好序的一系列 `检索文档`（Retrieval Documents）。
然后我们会从其中挑选最相似的 `k` 个结果，将它们和用户查询拼接成prompt的形式，输入到大模型。
最后，大型模型就能够依据所提供的知识来生成回复，从而更有效地解答用户的问题。
至此，一个完整的RAG链路就构建完毕了。

## 1.2 开源RAG框架

开源社区中已经涌现出了众多RAG框架，例如：
- [TinyRAG](https://github.com/KMnO4-zx/TinyRAG)：DataWhale成员宋志学精心打造的纯手工搭建RAG框架。
- [LlamaIndex](https://github.com/run-llama/llama_index)：一个用于构建大语言模型应用程序的数据框架，包括数据摄取、数据索引和查询引擎等功能。
- [LangChain](https://github.com/langchain-ai/langchain)：一个专为开发大语言模型应用程序而设计的框架，提供了构建所需的模块和工具。
- [QAnything](https://github.com/netease-youdao/QAnything)：网易有道开发的本地知识库问答系统，支持任意格式文件或数据库。
- [RAGFlow](https://github.com/infiniflow/ragflow)：InfiniFlow开发的基于深度文档理解的RAG引擎。

# 2 源2.0-2B RAG实战

## 2.1 环境准备

```Bash
git lfs install
git clone https://www.modelscope.cn/datasets/Datawhale/AICamp_yuan_baseline.git
cp AICamp_yuan_baseline/Task\ 3：源大模型RAG实战/* .
```
`Task 3：源大模型RAG实战.ipynb`，然后运行所有单元格。
需要在环境中安装`streamlit`。
```Shell
# 安装 streamlit
pip install streamlit==1.24.0
```

## 2.2 模型下载
向量模型通常采用BERT架构，它是一个Transformer Encoder。
选用基于BERT架构的向量模型 `bge-small-zh-v1.5`，它是一个4层的BERT模型，最大输入长度512，输出的向量维度也为512。

## 2.3 RAG实战

### 2.3.1 索引

```Python
# 定义向量模型类
class EmbeddingModel:
    """
    class for EmbeddingModel
    """

    def __init__(self, path: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(path)

        self.model = AutoModel.from_pretrained(path).cuda()
        print(f'Loading EmbeddingModel from {path}.')

    def get_embeddings(self, texts: List) -> List[float]:
        """
        calculate embedding for text list
        """
        encoded_input = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        encoded_input = {k: v.cuda() for k, v in encoded_input.items()}
        with torch.no_grad():
            model_output = self.model(**encoded_input)
            sentence_embeddings = model_output[0][:, 0]
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.tolist()
```

`EmbeddingModel` 类还有一个 `get_embeddings()` 函数，它可以获得输入文本的向量表示。

注意，这里为了充分发挥GPU矩阵计算的优势，输入和输出都是一个 `List`，即多条文本和他们的向量表示。

### 2.3.2 检索

```Python
# 定义向量库索引类
class VectorStoreIndex:
    """
    class for VectorStoreIndex
    """

    def __init__(self, doecment_path: str, embed_model: EmbeddingModel) -> None:
        self.documents = []
        for line in open(doecment_path, 'r', encoding='utf-8'):
            line = line.strip()
            self.documents.append(line)

        self.embed_model = embed_model
        self.vectors = self.embed_model.get_embeddings(self.documents)

        print(f'Loading {len(self.documents)} documents for {doecment_path}.')

    def get_similarity(self, vector1: List[float], vector2: List[float]) -> float:
        """
        calculate cosine similarity between two vectors
        """
        dot_product = np.dot(vector1, vector2)
        magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
        if not magnitude:
            return 0
        return dot_product / magnitude

    def query(self, question: str, k: int = 1) -> List[str]:
        question_vector = self.embed_model.get_embeddings([question])[0]
        result = np.array([self.get_similarity(question_vector, vector) for vector in self.vectors])
        return np.array(self.documents)[result.argsort()[-k:][::-1]].tolist() 
```
上文提到 `get_embeddings()` 函数支持一次性传入多条文本，但由于GPU的显存有限，输入的文本不宜太多。
所以，如果知识库很大，需要将知识库切分成多个batch，然后分批次送入向量模型。
这里，因为我们的知识库比较小，所以就直接传到了 `get_embeddings()` 函数。

### 2.3.3 生成

```Python
# 定义大语言模型类
class LLM:
    """
    class for Yuan2.0 LLM
    """

    def __init__(self, model_path: str) -> None:
        print("Creat tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, add_eos_token=False, add_bos_token=False, eos_token='<eod>')
        self.tokenizer.add_tokens(['<sep>', '<pad>', '<mask>', '<predict>', '<FIM_SUFFIX>', '<FIM_PREFIX>', '<FIM_MIDDLE>','<commit_before>','<commit_msg>','<commit_after>','<jupyter_start>','<jupyter_text>','<jupyter_code>','<jupyter_output>','<empty_output>'], special_tokens=True)

        print("Creat model...")
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()

        print(f'Loading Yuan2.0 model from {model_path}.')

    def generate(self, question: str, context: List):
        if context:
            prompt = f'背景：{context}\n问题：{question}\n请基于背景，回答问题。'
        else:
            prompt = question

        prompt += "<sep>"
        inputs = self.tokenizer(prompt, return_tensors="pt")["input_ids"].cuda()
        outputs = self.model.generate(inputs, do_sample=False, max_length=1024)
        output = self.tokenizer.decode(outputs[0])

        print(output.split("<sep>")[-1])
```

这里我们传入 `Yuan2-2B-Mars` 的模型路径，新建一个 `LLM` 对象 `llm`。
初始化时自动加载源大模型的tokenizer和模型参数。


# 3 课后作业

![](https://github.com/SunXiaoXiang/RAG/blob/main/Pasted%20image%2020240815224558.png)

## 3.1 知识库构建
- 确定想要开发应用所在的领域：大模型在哪些领域还存在问题？能否通过知识库进行解决？
在以下领域还存在一些问题：    
1. **教育领域**：教育内容需要个性化和适应性，大模型需要能够根据不同学生的需求进行调整。
通过构建专门的知识库，可以在一定程度上解决这些问题。知识库可以包含最新的领域特定数据和规则，帮助大模型更好地理解和处理特定领域的信息。

- 收集领域数据：该领域的数据有哪些来源？百度百科？书籍？论文？
1. **公开数据库和资源**：
    - **政府和国际组织**：如世界银行、联合国数据、国家统计局等，提供大量经济、社会、环境等方面的数据。
    - **学术机构**：大学和研究机构经常发布研究数据集，涵盖各个学科领域。
    - **行业组织**：如行业协会、专业团体等，可能提供特定行业的统计数据和报告。
        
2. **在线平台和资源**：
    - **百度百科**：提供基础的领域知识和概念解释。
    - **维基百科**：提供多语言的广泛知识覆盖。
    - **专业网站和论坛**：如GitHub、Stack Overflow等，提供技术领域的数据和讨论。
    - **新闻媒体**：如新华社、人民日报等，提供最新的社会经济新闻和分析。
        
3. **出版物**：
    - **书籍**：提供深入的理论和实践知识。
    - **期刊和论文**：提供最新的研究成果和趋势，如CNKI（中国知网）、PubMed等。
    - **报告和白皮书**：行业报告、市场分析报告等，提供深入的行业洞察。
        
4. **企业内部资源**：
    - **内部数据库**：企业可能拥有自己的客户数据、交易数据等。
    - **合作伙伴**：与供应商、客户等合作伙伴共享数据。
        
5. **社交媒体和网络平台**：
    - **微博、微信**：提供社会热点和用户生成内容。
    - **Twitter、Facebook**：提供全球范围内的社交数据。
        
6. **专业数据提供商**：
    - **数据市场**：如阿里云数据市场、腾讯云数据市场等，提供各种类型的数据集。
    - **第三方数据服务公司**：提供定制化的数据收集和分析服务。


- 构建知识库：收集好的数据需要哪些预处理步骤？数据清洗？去重？
收集好的数据需要进行以下预处理步骤：
1. **数据清洗**：去除无效和错误的数据，确保数据的准确性和可用性。
2. **去重**：删除重复的数据，避免重复学习和处理。
3. **标注和分类**：对数据进行标注和分类，便于模型理解和处理。
4. **格式统一**：将数据转换为统一的格式，便于存储和处理。
5. **数据增强**：通过合成或扩充数据，提高模型的泛化能力。
    

通过这些步骤，可以构建一个高质量的知识库，为大模型提供可靠和丰富的数据支持。
## 3.2 RAG实战

- 知识库索引：知识库怎么切分效果最好？考虑到效果和效率等因素，哪个向量模型更适配？
**知识库切分策略**：
1. **按主题切分**：将知识库按不同的主题或领域进行切分，便于针对特定领域进行快速检索。
2. **按文档类型切分**：如将书籍、论文、报告等不同类型的文档分开存储，便于根据文档类型进行检索。
3. **按时间切分**：对于时间敏感的数据，可以按时间进行切分，便于检索最新或特定时间段的数据。
4. **按结构切分**：如将结构化数据和非结构化数据分开存储，便于分别处理。

- 检索：如果知识库比较大或者为了实现更快的检索，需要哪些工具？
需要考虑知识库的规模、数据类型、查询复杂度以及系统的可扩展性和维护成本。通常，结合多种工具和技术可以实现更高效和灵活的检索系统。例如，可以使用Elasticsearch或Solr进行全文搜索，同时使用FAISS或Annoy进行向量检索，以满足不同类型的查询需求。
    
- 生成：检索出内容怎么能被大模型利用好？prompt怎么调优？
**Prompt调优**：
1. **明确目标**：确保prompt明确表达了生成任务的目标和要求。
2. **提供示例**：在prompt中提供一些示例，帮助模型理解预期的输出格式。
3. **分步引导**：将复杂的任务分解为多个简单的步骤，逐步引导模型生成内容。
4. **反馈循环**：根据模型的输出进行反馈，调整prompt以获得更好的结果。
通过这些策略和工具，可以有效地构建和利用知识库，提高检索和生成的效率和效果。





