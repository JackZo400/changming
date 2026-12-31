# 长明：面向持续智能的仿生整合架构（CM-2）

[论文 PDF](paper/长明_v3.2_送审稿.pdf) · [架构图](paper/fig1.png) · [模型](code/model.py) · [实验脚本](code/run.py) · [结果](results/) · [文件索引](README-package.md)

一篇论文，加上它背后跑过的代码和结果。写的是「一个有限状态的模型，能不能带着记忆一直活下去」这件事——不是造出持续智能，是把问题拆成能被证伪的几块，然后诚实地报告哪块没跑通。

## Research focus · 研究方向

长明（ChangMing，CM）是一系列探索持续学习、长期状态与自主成长型 AI 的研究实验。CM-2 是其中一个可复核的有限状态原型，关注记忆保存、受约束写入和持续学习机制，而不是宣称已实现自主成长或通用智能。

ChangMing explores continual learning, persistent state and adaptive AI architectures. CM-2 is an experimental mechanism study, not a demonstrated autonomous general intelligence system.

**作者**：赵佳琪（2026-12）

- 论文：`paper/长明_v3.2_送审稿.pdf`（20 页，13 章 + 参考文献）
- 图 1：`paper/fig1.png` / `paper/fig1.svg`（五层结构与回路）
- 代码：`code/`（字节级 Elman RNN + 槽位记忆 + 写入闸门，287,360 参数）
- 结果：`results/`（66 份 JSON）、`logs/`

## 它说什么

核心主张分三层，每层的强弱不一样：

1. **状态有上界**（可证）：固定有限状态的序列模型，能保真的信息量有上限。这是引理，不是发现。
2. **上界可以用「状态 + 外置槽位 + 写入预算」绕过一部分**（本文的架构主张）：记忆不塞进 hidden state，而是放进可寻址的槽位，写多少由预算 B 管。
3. **这套东西在真实协作轨迹上不遗忘、可被闸门拦住**（实测，也是本文最弱的一环）：只做了小规模验证，尺度、语料、评测都有限。

第 8、9、11 章写的就是它在哪里会失败、降级到什么程度、还有哪些威胁没排掉。**不要把第 7 章的数字当成能力证明**，那是一轮机制核验。

## 目录

```
paper/     PDF、docx、图 1
code/      model.py  run.py  summarize.py  gen.py  bench.py  run*.sh
results/   每轮实验的 JSON（见下方「哪些结果不能引」）
logs/      跑实验时的终端日志
docs/      框架文档、给起草者的提示词、补丁单、放大档报告
layout/    从 docx 到 PDF 的排版脚本（build_html.py / print.mjs / fig.py）
```

## 检查已有结果

仓库内有 33 份顶层实验输出和 33 份对应的子目录日志，合计 66 份 JSON。它们不能当作 66 次独立实验。[汇总脚本](code/summarize.py) 扫描脚本所在目录的 `out*/*.json`，不读取命令行传入的结果路径。

在仓库根目录执行以下命令，用临时副本读取历史结果，无需训练或模型权重：

```bash
report="$(mktemp -d)" &&
cp code/summarize.py "$report/" &&
cp -R results/out* "$report/" &&
python3 "$report/summarize.py"
```

汇总脚本会将不同轮次一起列出。引用前请核对下方的筛选说明和论文第 7 章，尤其注意重复记录、回放比例和语料规模。

## 重新运行实验

使用 Python 3 和 NumPy。先检查 [run.py](code/run.py) 的 `DOMAINS`。当前版本按路径读取 Twisted 源码、C 头文件和 NumPy 源码，仓库没有附带三份语料。

| 数据域 | 默认目录 | 文件 |
| --- | --- | --- |
| py_twisted | `/usr/lib/python3/dist-packages/twisted` | `*.py` |
| c_headers | `/usr/include` | `*.h` |
| py_numpy | `/usr/lib/python3/dist-packages/numpy` | `*.py` |

仅在虚拟环境中安装 Python 包不一定会填充这些系统目录。路径不一致时请在本地副本中调整，并记录源码版本。先检查各域实际读入的字节数，再比较实验结果。历史脚本 `run_v10.sh` 会切换到上级目录，按当前布局直接执行会找不到 `run.py`。

在仓库根目录开始，使用新的输出目录，避免覆盖旧记录：

```bash
cd code
output="$(mktemp -d "$PWD/out_local.XXXXXX")"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 run.py --bytes 1000000 --hidden 384 --epochs 10 --out "$output"
python3 summarize.py
```

种子默认 `20261202`；论文里另用了 `777`、`20261203`。写入预算 B = ρ × 984,000 训练字节 × 轮数——984,000 是已扣掉 16,000 字节验证集之后的训练量。

**权重没放进仓库**（各 arm 的 .npz 合计约 300 MB）：重新生成需要对应的语料、运行配置和种子，论文复核用不到二进制。

## 哪些结果不能引

`results/` 里不是每份都能当证据：

- `out_v2` / `out_v3` / `out_v4`：2 MB 批次的老代码，与现稿口径不同
- `out_smoke*`：2 epoch 冒烟，只验通路
- `out_A1` / `out_A2` / `out_A3`：没记 replay 比例
- `out_v6` 与 `out_v7` 数值完全相同；`out_v9_A3r050` 与 `out_v9_A3r050s` 也是同一份——别当两次独立实验

论文只引第 7 章那几张表里的数字。

## 许可

- 代码（`code/`、`layout/`）：MIT，见 `LICENSE`
- 论文文字与图：CC BY 4.0

## 作者与致谢

正文由 Claude 起草；框架设计、数值审计、图 1、排版与 PDF 由爱绫（AI 助手）完成；所有结论、取舍与署名由赵佳琪负责。
