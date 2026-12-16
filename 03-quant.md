[目录](README.md) · 03 / 04

# 从 float 到 INT8，为什么还要存一个浮点数？

对比 [run.c 的矩阵乘法](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L217-L229) 和 [runq.c 的矩阵乘法](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L317-L342)，接口只多了个 QuantizedTensor 的概念。真正发生变化的是数组的解释方式。

## 先把四个数存进四个字节

假设一组数是 `[-1.27, -0.50, 0.20, 1.00]`。若直接强转成整数，小数信息会丢掉很多。先找绝对值最大项 1.27，再除以 127，得到这组共用的刻度 s = 0.01。

| 原值 x | 存入的整数 q = round(x/s) | 读回 q × s |
| ---: | ---: | ---: |
| -1.27 | -127 | -1.27 |
| -0.50 | -50 | -0.50 |
| 0.20 | 20 | 0.20 |
| 1.00 | 100 | 1.00 |

这组恰好都落在刻度上。换成 0.204 就会读回 0.20。若同组突然出现 127，刻度变为 1，连 0.20 都只能存成 0。**分组能把极端值的影响限制在一小段里。**

四个 INT8 加一个 FP32 刻度，一共 8 字节，原来需要 16 字节。若每 64 个数共用一个刻度，就是 68 对 256 字节，约缩小到原来的 26.6%。这是数组负载的计算，没算对齐、结构体和其他未量化数据。

## 乘法怎么改？

假设输入和权重各有自己的刻度 sx 和 sw。组内每对数的乘积都带同样的 sx × sw，因此先用整数累加一整组，再乘两个刻度。**下一组的刻度可能不同，不能一直加到行尾才统一缩放。**

用 Python 3 跑这个小实验。第一组故意放一个大数，最后一组全零。改动组长，看看误差来自哪里。

```python
from math import floor, copysign

def pack(xs):
    scale = max(map(abs, xs)) / 127 or 1.0
    q = [int(copysign(floor(abs(x / scale) + 0.5), x)) for x in xs]
    return q, scale

def dot(x, w):
    return sum(a * b for a, b in zip(x, w))

def qdot(x, w, group):
    assert len(x) == len(w) and group > 0 and len(x) % group == 0
    out = 0.0
    for i in range(0, len(x), group):
        a, sx = pack(x[i:i+group])
        b, sw = pack(w[i:i+group])
        out += dot(a, b) * sx * sw
    return out

x = [127, 1, 0.2, 0.4, 0, 0, 0, 0]
w = [0, 1, 1, 1, 0, 0, 0, 0]
print("参考值", dot(x, w))
for group in (2, 4, 8):
    print(group, round(qdot(x, w, group), 5))
```

参考值约 1.6。组长 4 和 8 都只得到 1；组长 2 时，0.2 和 0.4 获得自己的刻度，结果接近 1.6。故意用零权重挡住 127 的直接贡献，就能单独看到它对同组小数的影响。

## 回到 C 源码，找出谁变小了

| 断点 | 读代码时盯什么 |
| --- | --- |
| [runq.c 139–172](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L139-L172) | quantize 先找组内最大绝对值，写 s，再写 q。原函数直接除以 scale，全零组要留意除零；上面的教学例子显式处理了它。 |
| [193–216](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L193-L216) | RMSNorm 系数仍为浮点。词嵌入在文件中量化，加载后又展开成 float 供查表。Q、K、V、O 和 FFN 三个矩阵都按量化格式读取。 |
| [219–240](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L219-L240) | 文件头给出版本和组长。读取方和写入方要约定同一布局。 |
| [364–378](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L364-L378) | 当前激活值也临时量化，再交给矩阵乘法。已经存好的权重无需每步重新压缩。 |
| [437–480](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c#L437-L480) | 输出投影、前馈层和最终分类器也用了量化乘法，结果仍回到浮点。 |

循环按完整组处理，检查行宽能否被组长整除。只改一个指针类型，或者把 stories15M.bin 改名给 runq，都无法完成格式转换。

## 社区为什么也能做量化？

拿到允许处理的权重和架构信息后，转换工具可以逐张量读取数值，选取量化方式，把整数、缩放参数、形状和类型按约定写回。读取方靠格式和算子实现解码。原始小数通常无法精确恢复。

[GGUF 规范](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)定义容器布局。不同张量可以用不同类型，具体算法要看对应的量化实现。上面的对称 INT8 是入门例子，不能按这个公式解码 IQ2 或 Q4_K。判断量化是否划算，至少一起测内存、吞吐和固定任务的正确率。

[下一篇 · 从推理回到训练](04-training.md)
