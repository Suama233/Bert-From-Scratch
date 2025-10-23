## About

一个利用 torch 从零开始构造的 bert 模型 , 默认采用了比较小的的模型尺寸 , 在不使用 huggingface 相关 api 的情况下实现了完整的模型构建 , 数据处理 , 训练评估 , 使用的流程 , 同时用 ipynb 记录了相关笔记 .

有基本的 transformer 知识以及 torch 相关基本知识后可看 . 可看另一个仓库 [Transformer-From-Scratch](https://github.com/Suama233/TransformerFromScratch) . 两个仓库在知识面上是互补的 . 如果有哪里大段的没有笔记 , 可能是已经在那里讨论过了 .

对原仓库的结构进行了 torch 化的改装 , 去掉了其对 python2 的兼容的努力 , 整体改成了 OOP , 其中 tokenizer 基本进行了等价的转换 , 而其他部分选择总结功能后重构 , 但努力还原了源代码的逻辑效果与功能 . 

## Structure

总体而言分为了两个部分 : src 文件夹保存了所有要用到的代码 , 只含有基本的注释 . src_with_explanation 中有对应的 .ipynb 文件 , 包含对应代码的笔记 . 附属文件夹中 , resources 保存了 tokenizer 用到的字典 ( 由 bert 模型本身提供 , 且这里用的是 uncased_L-12_H-768_A-12 版本的 ) . wikitext 是用到的数据集 . 这里训练用的是一个比较小的数据集 wikitext-2 raw-v1 , 其中一个文件夹存了 .parquet 文件 , 一个文件夹保存了处理后的 .pkl 文件 . 另一个文件夹 model_weights 保存了各个 epoch 的 checkpoint .

## How to use 

### 关于使用

**首先将 config 文件中的所有路径改成自己环境的路径** ( 建议用绝对路径 , 不然总会有莫名其妙的路径错误 )

如果想要训练 , 可以移除已经训练好的 checkpoints 后直接运行 train_start.py .

训练完成后 , 可以在 appendix.ipynb 对应部分自己输入任务查看效果 . 

训练涉及的参数都可以在 config.py 进行修改 .

### 关于写的顺序

一个大概的路线是 model / tokenizer ==> tokenizer / token ( 二者交际没太大 , 先后顺序可变 ) ==> data ==> trainer , 并在过程中补全 config

## Reference

[BERT 原论文](https://arxiv.org/abs/1810.04805)

[官方实现仓库](https://github.com/google-research/bert)

## 乱七八糟 

其实这里最后的 test 与模型输入处理完全烂尾了 . **主要原因是 tokenize 职责没划分好** . 

现在来看 hugging face 将 tensor 化等一系列序列处理操作集成在 tokenizer 上而非训练集处理类上是完全正确的 . 这里开始时尝试尽量复刻源代码的职能安排 , 结果在最后发现要写一个和原所有数据处理库加起来还一样长 , 且里面的函数全是重复且需要微调的东西时彻底红温了 .

有人可能会问 : 主播你为什么不把那些函数抽出来封到一个工具类里呢 ? 然后你会发现 , 这个东西 , 其实和 huggingface 的 tokenizer 更像 (

这里相当于一个惨痛的教训了 , 科研这么一次以后应该也就不会这样安排了 . 

另外一个大问题是 , 插入特殊 token 的时机在这个模型里是错的 . 这里导致原 token 完全没被用上 , 因为比如 `[CLS]` 会被切成 `'[', 'cls', ']'` , 写的时候忘了这个事情了 , 再发现的时候已经训完模型了 , 只能说是妈妈生的 

不过这些问题与其在这里没完没了的修 , 不如知道后在下次做的更好 , 也就不沉没太多时间了

另外 , 这个文件里没有存模型的 checkpoints , 因为太大了完全传不上去 ( 到了这一步还在被卡住 , 什么 lesson 5 ) 将来更高级的工具学会了可能会学会寄存 checkpoints 的更好方法 , 但那是不知道什么时候的将来了 ...
