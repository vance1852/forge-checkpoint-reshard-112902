# 训练检查点的布局语言与跨卡重分片装载

fixtures/program.txt 保存源声明或示例规程。fixtures/records.json 保存与之对应的合成工位或业务记录。

## 交换约定

rect 为行列的左闭右开范围。epoch 与 step 标识保存点。values 是合成小张量的原始平面数据。complete 表示该片可用于其原保存点，不代表训练组完整。

## 读取资料

使用 Node.js 24.22.2，依赖为标准库。在项目根目录运行 node --test 核对交换资料，运行 node input.mjs 可查看源声明大小及记录根字段。亦可给读取入口传入相同格式的另一个资料目录。manifest.json 保存源声明和记录原始字节的 SHA-256。

## 布局语言

src/layout.mjs 解析布局声明（`#` 起为注释）：

```
tensor W shape [4,4] layout row        参数张量；layout 为维度次序 row|column|[轴置换]
tensor M optimizer_of W layout column  W 的动量：同形不同值，形状可继承，进同一训练分组
view tied = transpose(W)               共享视图：alias / transpose / permute(W, [1,0])
replica W 2                            复制因子（默认 1）
save step at four by tile rows 2       源端：4 个计算单元，按逻辑行带每片 2 行
load two by tile cols 2                目标端：2 个计算单元，按逻辑列带每片 2 列
```

单元数可写数字或 one..ten。tile rows|cols 指逻辑轴（rows=轴 0，cols=轴 1）上的等厚分带；实际到达的片段可能与 save 声明不一致，编译以片段为准并对照声明告警（saveCheck）。

## 编译迁移计划

`node cli.mjs plan [资料目录] [--out 计划.json]` 为快照编译迁移计划（src/compile.mjs）：

- 归并：视图名分片按坐标变换归入基础存储（两个名字引用同一组权重）；optimizer_of 只是同形，进训练分组而不共享存储。
- 判定：只有单一 (epoch, step) 完整覆盖的张量才可恢复；多个版本碰巧填满同一区域不算可恢复（mixedCoverage）。同版本重叠时值一致为合法冗余（redundant）、不一致为冲突（conflicts，该版本作废）；被更新版本完全覆盖的旧片段为滞留（stale）。
- 调度：目标片按 load 声明切分、按 mapping.permutation 指派单元；同时保留的值不超过 singleBufferValues，超出则沿最长轴分段读写；写序由 records.target.writeOrder 决定。分片边界不一致时，每个目标片从多个源片段各读一段（boundary 标出只覆盖一部分的片段）。
- 产出：steps（含 reads 与 bufferPeak）、blocked、pending（仍待交接的区段，含补齐旧版本的替代方案）。

## 分批交接与装载

`node cli.mjs load [资料目录]` 模拟初始分片与较迟分片依次到达（src/loader.mjs），每批之后给出：

- inferenceOnly：可仅推理的独立参数（含其视图）；
- resumable：确实能从同一迭代继续训练的分组（组内成员在同一 (epoch, step) 各自完整覆盖）；
- receipts：回执对照——complete 且版本一致的范围可复用，staged 待版本凑齐后提交，版本不符列入 redeliver 重新交接；
- pending：仍待交接的区段。

execute 给出可装载结果：复用回执范围、提交暂存范围、装载新到范围；会话内已装载且版本未变的范围不重传，版本失效的范围列入 stale。`loader.resolveView(name, rect)` 把视图查询回查到实际存储的片段与元素偏移。

## 另一次保存记录与新设备布局

`node cli.mjs assess [资料目录] [--with 另一保存记录.json] [--load "two by tile rows 1"]`：把另一份记录作为新批次并入（更新的完整版本会使旧回执与已装载范围失效），或按新的 load 声明重排目标片，给出仍待交接的区段和可装载结果。
