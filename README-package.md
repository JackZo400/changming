# 长明 v3.2 送审稿 · 全部文件

作者：赵佳琪。正文由 Claude 起草；框架、数值审计、图 1、排版与 PDF 由爱绫完成。

## 论文/
- 长明_v3.2_送审稿.pdf —— 最终交付，20 页，含页脚页码（第 N 页 / 共 20 页）
- 长明_v3.2_送审稿.docx —— 同内容的 Word 版，可直接改字
- fig1.png / fig1.svg —— 图 1（分层与回路）位图与矢量源

## 排版/
- build_html.py —— 把 docx 的 word/document.xml 转成 paper.html 的脚本
- print.mjs —— chromium 打印成 PDF（A4，页边距 20/18/22/22，页脚页码）
- fig.py —— 用 cairosvg 画 fig1.svg 并导出 png
- paper.html —— 实际送印的那份 HTML（可单独打开看版式）

## 框架/
- CM-2-v3.0-框架-20261202.md —— 章节骨架 + 每节要写什么 + 数字表
- CM-2-v3.0-给Claude的提示词.md —— 交给 Claude 起草正文用的提示词
- CM-2-补丁单-给Claude-20261203.md —— 第三轮补丁（0–8 条，已全部并入本稿）
- CM-2-v3.1-changelog-20261202.md —— v3.0 → v3.1 改了什么
- CM-2-补篇-实测与局限-20261202.md —— 第 7 章的实测记录底稿
- CM-2-§6.6-放大档-REPORT-20261202.md —— 放大档那一轮的报告

## 代码/
- model.py —— 字节级 Elman RNN + 槽位记忆 + 闸门（287,360 参数）
- run.py —— 分域继续学习的三臂实验驱动（replay、闸门、写入预算）
- summarize.py —— 把 out*/ 的 JSON 汇成表
- gen.py / bench.py —— 语料生成与基准
- run_v10.sh / run_v9.sh / run5.sh —— 实际跑过的命令

## 结果/
每个子目录是一轮实验的 stats.json / 汇总。共 66 个 JSON。
**注意**：out_v2 / out_v3 / out_v4 是 2 MB 批次的老代码结果，out_smoke* 是 2 epoch 冒烟，
out_A1 / out_A2 / out_A3 没记 replay 比例——这几种在论文里一律不引。
out_v6 与 out_v7 数值完全相同，out_v9_A3r050 与 out_v9_A3r050s 也是同一份，别当两次独立实验。

## logs/
跑这些实验时的终端日志。

## 没打进来的
模型权重（各 arm 的 .npz，合计约 300 MB）没放，它们能从 model.py + run.py + 种子重新生成；
论文和复核用不到二进制权重。
