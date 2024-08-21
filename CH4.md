
## 微调技术介绍

### 大模型微调技术介绍

模型微调也被称为指令微调（Instruction Tuning）或者有监督微调（Supervised Fine-tuning, SFT），该方法利用成对的任务输入与预期输出数据，训练模型学会以问答的形式解答问题，从而解锁其任务解决潜能。经过指令微调后，大语言模型能够展现出较强的指令遵循能力，可以通过零样本学习的方式解决多种下游任务。

相较于预训练所需的海量数据，指令微调所需数据量显著减少，从几十万到上百万条不等的数据，均可有效激发模型的通用任务解决能力，甚至有研究表明，少量高质量的指令数据（数千至数万条）亦能实现令人满意的微调效果。这不仅降低了对计算资源的依赖，也提升了微调的灵活性与效率。

### 轻量化微调技术简介

由于大模型的参数量巨大， 进行全量参数微调需要消耗非常多的算力。为了解决这一问题，研究者提出了参数高效微调（Parameter-efficient Fine-tuning），也称为轻量化微调 （Lightweight Fine-tuning），这些方法通过训练极少的模型参数，同时保证微调后的模型表现可以与全量微调相媲美。

常用的轻量化微调技术有LoRA、Adapter 和 Prompt Tuning。

### LoRA技术简介

LoRA 是通过低秩矩阵分解，在原始矩阵的基础上增加一个旁路矩阵，然后只更新旁路矩阵的参数。



## 源2.0-2B微调实战

将进行 源2.0-2B 微调实战，我们使用一个简历命名实体识别的数据集进行微调，进而开发一个AI简历助手，进而可以批量地自动识别并提取简历中的关键信息（如姓名、教育背景、工作经历等），提升简历处理的效率。

  

具体来说，输入一个摘录自某简历的句子，模型需要识别出所有的命名实体。实体的类别包括：姓名（NAME）、国籍（CONT）、种族（RACE）、职位（TITLE）、教育背景（EDU）、专业（PRO）、组织名（ORG）、地名（LOC）。原始的数据来自于[BAAI/COIG-PC-Lite](https://hf-mirror.com/datasets/BAAI/COIG-PC-Lite)。

### 环境准备

```Bash
git lfs install
git clone https://www.modelscope.cn/datasets/Datawhale/AICamp_yuan_baseline.git
cp AICamp_yuan_baseline/Task\ 4：源大模型微调实战/* .
```
双击打开`Task 4：源大模型微调实战.ipynb`，运行所有单元格。

### 模型下载

选择通过魔搭进行下载。下载完成后，会在当前目录增加一个名为 `IEITYuan` 的文件夹，其中 `Yuan2-2B-Mars-hf` 里面保存着我们下载好的源大模型。

### 数据处理

我们使用 `pandas` 进行数据读取，然后转成 `Dataset` 格式。加载 tokenizer:，使用tokenizer将文本转成id，同时将 `input` 和 `output` 拼接，组成 `input_ids` 和 `attention_mask` 。
这里我们可以看到，源大模型需要在 `input` 后面添加一个特殊的token `<sep>`， 在 `output` 后面添加一个特殊的token `<eod>`。
同时，为了防止数据超长，还有做一个截断处理。然后使用 `map` 函数对整个数据集进行预处理：

处理完成后，我们使用tokenizer的decode函数，将id转回文本，进行最后的检查：

### 模型实战
加载源大模型参数，然后打印模型结构
为了进行模型使用训练，需要先执行 `model.enable_input_require_grads()` 
打印下模型的数据类型
我们使用Lora进行轻量化微调，首先需要配置 `LoraConfig`：
通过 `model.print_trainable_parameters()`，可以看到需要训练的参数在所有参数中的占比
同时初始化一个 `Trainer`:
最后运行 `trainer.train()` 执行模型训练


###  效果验证

通过定义一个生成函数 `generate()`，来进行效果验证
定义好输入的prompt template，这个要和训练保持一致。
训练完成后，我们尝试使用训练好的模型，搭建Demo。

重要的事情，重启动内核，请空内存，我之前多次有问题，就是这部没执行


启动streamlit服务
```Shell
streamlit run Task\ 4\ 案例：AI简历助手.py --server.address 127.0.0.1 --server.port 6006
```

![](https://github.com/SunXiaoXiang/RAG/blob/main/ch401.png)

